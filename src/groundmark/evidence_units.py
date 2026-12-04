import hashlib
import logging
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import accumulate
from typing import Literal

from markdown_it import MarkdownIt
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
# PROVISIONAL: existing bound on the rendered text kept per page, unjustified, debt.
# It now counts rendered unit text, so Markdown link targets no longer consume it.
PAGE_CHAR_LIMIT = 200_000
# PROVISIONAL: storage bound on raw Markdown per revision, about 3x the longest page seen
# in the 15-page Tavily Extract sample (315,366 characters); bounds memory, not evidence.
RAW_CHAR_LIMIT = 1_048_576
WINDOW_CHARS = 1200  # Provisional: carried over from the snippet-era pipeline; not tuned

UnitType = Literal["heading", "paragraph", "list_item", "table_row", "table_caption", "block"]
HeaderStatus = Literal["gfm", "inferred", "unknown", "width_mismatch"]
Reliability = Literal["ok", "inferred", "low"]


class EvidenceUnit(BaseModel):
    unit_id: str
    type: UnitType
    start: int
    end: int
    heading_path: list[str] = Field(default_factory=list)
    table_id: str | None = None
    header_cells: list[str] | None = None
    header_status: HeaderStatus | None = None
    structure_reliability: Reliability = "ok"


class SourceRevision(BaseModel):
    source_id: str
    url: str = ""
    retrieved_at: str
    content: str
    exact_content_sha256: str
    extraction_method: str = "tavily_extract_markdown_basic"
    completeness_status: Literal["complete", "truncated", "failed"] = "complete"
    truncated_at_chars: int | None = None
    raw_chars: int | None = None
    dropped_units: int = 0
    units: list[EvidenceUnit] = Field(default_factory=list)


class FetchFailure(BaseModel):
    source_id: str = ""
    url: str
    reason: str


class UnitWindow(BaseModel):
    unit_ids: list[str]
    text: str


def make_revision(
    source_id: str,
    content: str,
    retrieved_at: str,
    extraction_method: str = "tavily_extract_markdown_basic",
    *,
    url: str = "",
) -> SourceRevision:
    """Keep whole evidence units within the rendered-text bound.

    Raw Markdown is stored up to RAW_CHAR_LIMIT. Units are kept in document order while
    their rendered text fits PAGE_CHAR_LIMIT; the first unit that does not fit and every
    later unit are dropped, so no row or paragraph is cut. If the raw bound cut the page,
    the last unit is dropped as well because it may be partial. truncated_at_chars is the
    raw offset where retained evidence ends.
    """
    raw_cut = len(content) > RAW_CHAR_LIMIT
    retained = content[:RAW_CHAR_LIMIT]
    revision = SourceRevision(
        source_id=source_id,
        url=url,
        retrieved_at=retrieved_at,
        extraction_method=extraction_method,
        content=retained,
        exact_content_sha256=hashlib.sha256(retained.encode("utf-8")).hexdigest(),
        raw_chars=len(content),
    )
    segmented = segment(retained)
    candidates = segmented[:-1] if raw_cut else segmented
    kept = []
    size = 0
    for unit in candidates:
        size += bool(kept) + len(render_unit(unit, revision))
        if size > PAGE_CHAR_LIMIT:
            break
        kept.append(unit)
    dropped = len(segmented) - len(kept)
    if raw_cut or dropped:
        revision.completeness_status = "truncated"
        revision.truncated_at_chars = kept[-1].end if kept else 0
    revision.dropped_units = dropped
    revision.units = kept
    return revision


def _code_end(text: str, start: int) -> int:
    end = start + 1
    while end < len(text) and text[end] == "`":
        end += 1
    delimiter = text[start:end]
    for match in re.finditer(r"`+", text[end:]):
        if match.group() == delimiter:
            return end + match.end()
    return end


def _link(text: str, start: int) -> tuple[int, str] | None:
    """Return the end and visible label of an inline link or image."""
    bracket = start + int(text.startswith("![", start))
    pos = bracket + 1
    depth = 1
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == "`":
            pos = _code_end(text, pos)
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                break
        pos += 1
    if not text.startswith("](", pos):
        return None
    label = text[bracket + 1 : pos]
    pos += 2
    depth = 1
    quote = ""
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if quote:
            if char == quote:
                quote = ""
        elif char in {'"', "'"} and text[pos - 1].isspace():
            quote = char
        elif char == "<" and text[pos - 1] == "(":
            quote = ">"
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return pos + 1, label
        pos += 1
    return None


def _inline(text: str) -> Iterator[tuple[str, str, bool]]:
    """Yield original pieces, visible text, and unprotected cell boundaries."""
    pos = 0
    while pos < len(text):
        char = text[pos]
        end = pos + 1
        visible = None
        if char == "\\":
            end = min(len(text), end + 1)
        elif char == "`":
            end = _code_end(text, pos)
        elif char == "[" or text.startswith("![", pos):
            link = _link(text, pos)
            if link:
                end, label = link
                visible = "" if char == "!" else _plain(label)
        elif char != "|":
            while end < len(text) and text[end] not in "\\`[!|":
                end += 1
        original = text[pos:end]
        yield original, original if visible is None else visible, char == "|"
        pos = end


def _plain(text: str) -> str:
    return " ".join("".join(visible for _, visible, _ in _inline(text)).split())


def _plain_cell(text: str) -> str:
    parts = (
        visible.replace("|", r"\|") if original != visible else visible
        for original, visible, _ in _inline(text)
    )
    return " ".join("".join(parts).split())


def split_cells(line: str) -> list[str]:
    """Split the inside of a pipe-delimited row, keeping empty and surplus cells."""
    cells = []
    parts = []
    for original, _, boundary in _inline(line.strip()[1:-1]):
        if boundary:
            cells.append("".join(parts).strip())
            parts.clear()
        else:
            parts.append(original)
    cells.append("".join(parts).strip())
    return cells


def _separator(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-+:?", cell) for cell in cells)


def _numeric(cell: str) -> bool:
    value = cell.strip("*_` ")
    return bool(
        re.fullmatch(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?", value)
        or re.fullmatch(r"\d{4}(?:\s*[-–—/]\s*\d{2,4})[*.]?", value)
    )


def _header(rows: list[tuple[int, list[str]]], separators: set[int]):
    data = [(index, cells) for index, cells in rows if index not in separators]
    if not data:
        return None, None, "unknown"
    first, cells = data[0]
    visible = [_plain_cell(cell) for cell in cells]
    if first + 1 in separators and any(visible):
        return first, visible, "gfm"
    width = Counter(len(cells) for _, cells in data).most_common(1)[0][0]
    for index, cells in data:
        visible = [_plain_cell(cell) for cell in cells]
        if any(_numeric(cell) for cell in visible):
            break
        if len(cells) == width and all(visible):
            return index, visible, "inferred"
    return None, None, "unknown"


def _table_units(lines, offsets, start, end, table_id, heading_path):
    rows = [(index, split_cells(lines[index])) for index in range(start, end)]
    separators = {index for index, cells in rows if _separator(cells)}
    header_index, header, status = _header(rows, separators)
    units = []
    for index, cells in rows:
        if index in separators:
            # Punctuation stays covered by the adjacent unit's raw span, never a cited row.
            if units:
                units[-1].end = offsets[index + 1]
            continue
        caption = header_index is not None and index < header_index and sum(map(bool, cells)) == 1
        mismatch = not caption and header is not None and len(cells) != len(header)
        row_status = "width_mismatch" if mismatch else status
        reliability = {"gfm": "ok", "inferred": "inferred"}.get(row_status, "low")
        units.append(
            EvidenceUnit(
                unit_id="",
                type="table_caption" if caption else "table_row",
                start=offsets[index if units else start],
                end=offsets[index + 1],
                heading_path=heading_path,
                table_id=table_id,
                header_cells=header,
                header_status=row_status,
                structure_reliability=reliability,
            )
        )
    if not units:
        # A block of delimiters has no row that could carry its punctuation.
        units.append(_block(offsets[start], offsets[end], heading_path))
    return units


def _block(start: int, end: int, path: list[str]) -> EvidenceUnit:
    return EvidenceUnit(
        unit_id="",
        type="block",
        start=start,
        end=end,
        heading_path=path,
        structure_reliability="low",
    )


def coverage_ok(content: str, units: Iterable[EvidenceUnit]) -> bool:
    end = 0
    for unit in units:
        if not end <= unit.start < unit.end <= len(content) or content[end : unit.start].strip():
            return False
        end = unit.end
    return not content[end:].strip()


def _fallback(content: str) -> list[EvidenceUnit]:
    units = []
    start = end = offset = 0
    for line in content.splitlines(keepends=True):
        if line.strip():
            if start == end:
                start = offset
            end = offset + len(line)
        elif end > start:
            units.append(_block(start, end, []))
            start = end
        offset += len(line)
    if end > start:
        units.append(_block(start, end, []))
    return units


def _segment(content: str) -> list[EvidenceUnit]:
    # CommonMark line maps count CR, LF and CRLF; Python splitlines also counts Unicode LS etc.
    lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\Z", content)
    offsets = list(accumulate(map(len, lines), initial=0))
    blocks = [("block", index, 0) for index in range(len(lines))]
    headings = {}
    kinds = {
        "paragraph_open": ("paragraph", 1),
        "list_item_open": ("list_item", 2),
        "heading_open": ("heading", 3),
        "code_block": ("block", 4),
        "fence": ("block", 4),
        "html_block": ("block", 4),
    }
    # TODO: sentence units are a follow-up decision.
    tokens = MarkdownIt("commonmark").parse(content)
    for token_index, token in enumerate(tokens):
        if token.type not in kinds or not token.map:
            continue
        start, end = token.map
        kind, priority = kinds[token.type]
        if token.type == "heading_open":
            headings[start] = int(token.tag[1:]), _plain(tokens[token_index + 1].content)
        for index in range(start, end):
            if blocks[index][2] <= priority:
                blocks[index] = kind, token_index, priority

    pipe_lines = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        pipe_lines.append(
            blocks[index][2] < 4
            and len(stripped) >= 2
            and stripped.startswith("|")
            and stripped.endswith("|")
        )
        if blocks[index][2] < 4 and ("|" in line or "<" in line):
            # Inline HTML and ungrouped pipe syntax retain their original block text.
            if sum(boundary for _, _, boundary in _inline(line)) >= 2 or re.search(
                r"</?[A-Za-z][\w:-]*(?:\s[^<>]*)?/?>", line
            ):
                blocks[index] = "block", index, 0

    units = []
    path = []
    table_count = 0
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        end = index + 1
        if pipe_lines[index]:
            while end < len(lines) and pipe_lines[end]:
                end += 1
            if end > index + 1:
                table_count += 1
                units.extend(
                    _table_units(
                        lines, offsets, index, end, f"T{table_count}", [name for _, name in path]
                    )
                )
                index = end
                continue
        else:
            while end < len(lines) and not pipe_lines[end] and blocks[end] == blocks[index]:
                end += 1
        kind = blocks[index][0]
        if kind == "heading" and index in headings:
            level, name = headings[index]
            path = [(old, title) for old, title in path if old < level]
            path.append((level, name))
        units.append(
            EvidenceUnit(
                unit_id="",
                type=kind,
                start=offsets[index],
                end=offsets[end],
                heading_path=[name for _, name in path],
                structure_reliability="low" if kind == "block" else "ok",
            )
        )
        index = end
    return units


def segment(content: str) -> list[EvidenceUnit]:
    try:
        units = _segment(content)
        if not coverage_ok(content, units):
            raise ValueError("unit coverage")
    except Exception:
        logger.error("Evidence segmentation failed; preserving blank-line-separated blocks")
        units = _fallback(content)
    for ordinal, unit in enumerate(units, 1):
        unit.unit_id = f"U{ordinal}"
    return units


def render_unit(unit: EvidenceUnit, revision: SourceRevision) -> str:
    raw = revision.content[unit.start : unit.end]
    if unit.table_id:
        rows = [split_cells(line) for line in raw.splitlines() if line.strip()]
        rendered = [
            "| " + " | ".join(_plain_cell(cell) for cell in cells) + " |"
            for cells in rows
            if not _separator(cells)
        ]
        return " ".join(" ".join(rendered).split())
    return _plain(raw)


def _context(unit: EvidenceUnit) -> str:
    columns = " | ".join(unit.header_cells or [])
    return f"Columns: {columns} (header_status={unit.header_status})"


def _lines_for(unit, revision, previous, include_ids):
    lines = []
    if previous and int(unit.unit_id[1:]) != int(previous.unit_id[1:]) + 1:
        lines.append("…")
    if unit.table_id and (
        not previous
        or previous.table_id != unit.table_id
        or previous.header_status != unit.header_status
        or lines
    ):
        lines.append(_context(unit))
    text = render_unit(unit, revision)
    lines.append(f"[{unit.unit_id}] {text}" if include_ids else text)
    return lines


def render_units_with_offsets(
    units: Iterable[EvidenceUnit], revision: SourceRevision, *, include_ids: bool = True
) -> tuple[str, list[tuple[EvidenceUnit, int, int]]]:
    ordered = sorted({unit.unit_id: unit for unit in units}.values(), key=lambda unit: unit.start)
    lines = []
    spans = []
    cursor = 0
    previous = None
    for unit in ordered:
        addition = _lines_for(unit, revision, previous, include_ids)
        if previous:
            cursor += 1  # newline between chunks
        text = "\n".join(addition)
        lines.append(text)
        prefix = len("…\n") if addition[0] == "…" and len(addition) > 1 else 0
        spans.append((unit, cursor + prefix, cursor + len(text)))
        cursor += len(text)
        previous = unit
    return "\n".join(lines), spans


def render_units(
    units: Iterable[EvidenceUnit], revision: SourceRevision, *, include_ids: bool = True
) -> str:
    return render_units_with_offsets(units, revision, include_ids=include_ids)[0]


def unit_windows(
    units: Iterable[EvidenceUnit], revision: SourceRevision, budget: int = WINDOW_CHARS
) -> list[UnitWindow]:
    windows = []
    ids = []
    lines = []
    size = 0
    previous = None
    for unit in units:
        addition = "\n".join(_lines_for(unit, revision, previous, True))
        starts_table = unit.table_id is not None and previous and previous.table_id != unit.table_id
        if ids and (starts_table or size + 1 + len(addition) > budget):
            windows.append(UnitWindow(unit_ids=ids, text="\n".join(lines)))
            ids, lines, size = [], [], 0
            addition = "\n".join(_lines_for(unit, revision, None, True))
        size += bool(ids) + len(addition)
        ids.append(unit.unit_id)
        lines.append(addition)
        previous = unit
    if ids:
        windows.append(UnitWindow(unit_ids=ids, text="\n".join(lines)))
    return windows
