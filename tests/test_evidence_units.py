import hashlib
from collections import Counter

import pytest

from groundmark.evidence_units import (
    PAGE_CHAR_LIMIT,
    coverage_ok,
    make_revision,
    render_unit,
    render_units,
    render_units_with_offsets,
    segment,
    split_cells,
    unit_windows,
)

GFM = "| Year | Result |\n| :--- | ---: |\n| 2030 | 3 |\n| 2031 | 5 |"
LATE_HEADER = (
    "| | | |\n| --- | --- | --- |\n| Survey | | |\n| Year | Site | Size |\n| 2030 | East | 3 |"
)
WIDE = (
    "| |\n| --- |\n| Year | Site | Place | Size | Note |\n"
    '| 2030 | [East | Gate](../east "Name | Old") | ![A|B](pic) | 3 | **new** |\n'
    "| 2031 |  | `A|B` | 4 | east\\|west | extra |"
)
NO_SEPARATOR = "| Year | City | Area |\n| 2030 |  | North |\n| 2031 | West | |"
GLUED = "| Item | City | | --- | --- | | 2030 | xyz |"
DOCUMENT = "# Root\r\n\r\nA paragraph\r\ncontinues.\r\n\r\n## Child\r\n\r\n- One\r\n- Two\r\n\r\n# Next\r\n\r\nOther"


def revision(text):
    return make_revision("S1", text, "2030-01-01")


@pytest.mark.parametrize("content", [GFM, LATE_HEADER, WIDE, NO_SEPARATOR, GLUED, DOCUMENT])
def test_exact_offsets_coverage_and_stability(content):
    units = segment(content)
    covered = Counter(i for unit in units for i in range(unit.start, unit.end))
    assert all(covered[i] == 1 for i, char in enumerate(content) if not char.isspace())
    assert all(n == 1 for n in covered.values())
    assert units == segment(content)
    assert [u.unit_id for u in units] == [f"U{i}" for i in range(1, len(units) + 1)]
    assert coverage_ok(content, units)


def test_gfm_header_and_exact_separator_span():
    page = revision(GFM)
    header, first, second = page.units
    assert page.content[header.start : header.end] == "| Year | Result |\n| :--- | ---: |\n"
    assert render_unit(header, page) == "| Year | Result |"
    assert render_unit(first, page) == "| 2030 | 3 |"
    assert all(
        u.header_status == "gfm" and u.header_cells == ["Year", "Result"] for u in page.units
    )
    assert first.table_id == second.table_id == header.table_id


def test_empty_gfm_header_caption_and_later_header():
    page = revision(LATE_HEADER)
    _, caption, header, row = page.units
    assert caption.type == "table_caption"
    assert render_unit(caption, page) == "| Survey | | |"
    assert row.header_cells == header.header_cells == ["Year", "Site", "Size"]
    assert row.header_status == row.structure_reliability == "inferred"


def test_surplus_and_protected_cells_are_never_discarded():
    page = revision(WIDE)
    _, _, row, extra = page.units
    assert split_cells(page.content[row.start : row.end]) == [
        "2030",
        '[East | Gate](../east "Name | Old")',
        "![A|B](pic)",
        "3",
        "**new**",
    ]
    assert row.header_cells == ["Year", "Site", "Place", "Size", "Note"]
    assert split_cells(page.content[extra.start : extra.end]) == [
        "2031",
        "",
        "`A|B`",
        "4",
        "east\\|west",
        "extra",
    ]
    assert (extra.header_status, extra.structure_reliability) == ("width_mismatch", "low")
    assert render_unit(row, page) == r"| 2030 | East \| Gate | | 3 | **new** |"


def test_no_separator_empty_cells_and_unknown_header():
    page = revision(NO_SEPARATOR)
    assert page.units[1].header_status == "inferred"
    assert split_cells(render_unit(page.units[1], page)) == ["2030", "", "North"]
    assert split_cells(render_unit(page.units[2], page)) == ["2031", "West", ""]
    uncertain = segment("| 2030 | East |\n| Name | Place |")
    assert all((u.header_status, u.structure_reliability) == ("unknown", "low") for u in uncertain)


def test_glued_tables_and_html_are_exact_low_reliability_blocks():
    for text in (GLUED, "<table><tr><td>A</td></tr></table>", "A | B | C"):
        page = revision(text)
        (unit,) = page.units
        assert (unit.type, unit.structure_reliability) == ("block", "low")
        assert page.content[unit.start : unit.end] == text


def test_headings_lists_paragraphs_and_paths():
    page = revision(DOCUMENT)
    assert [(u.type, u.heading_path) for u in page.units] == [
        ("heading", ["Root"]),
        ("paragraph", ["Root"]),
        ("heading", ["Root", "Child"]),
        ("list_item", ["Root", "Child"]),
        ("list_item", ["Root", "Child"]),
        ("heading", ["Next"]),
        ("paragraph", ["Next"]),
    ]
    assert render_unit(page.units[1], page) == "A paragraph continues."


def test_render_targets_images_whitespace_and_code():
    text = 'A [place](path/deep(a) "old | site")\nwith ![icon](host/pic)  `[code](x)`.'
    page = revision(text)
    assert render_unit(page.units[0], page) == "A place with `[code](x)`."
    assert page.content == text


def test_windows_preserve_units_and_header_context_on_each_window():
    page = revision("Start.\n\n" + GFM + "\n\n" + "Word " * 80)
    windows = unit_windows(page.units, page, budget=65)
    assert [uid for window in windows for uid in window.unit_ids] == [u.unit_id for u in page.units]
    for window in windows:
        assert len(window.text) <= 65 or len(window.unit_ids) == 1
        for unit in (u for u in page.units if u.unit_id in window.unit_ids):
            assert render_unit(unit, page) in window.text
            if unit.table_id:
                assert window.text.startswith("Columns: Year | Result (header_status=gfm)")
    assert len(windows[-1].unit_ids) == 1


def test_discontinuous_evidence_rendering_offsets_and_deduplication():
    page = revision("One\n\nTwo\n\n" + GFM)
    selected = [page.units[-1], page.units[0], page.units[-1]]
    text, spans = render_units_with_offsets(selected, page)
    assert [u.unit_id for u, _, _ in spans] == ["U1", "U5"]
    assert text == "[U1] One\n…\nColumns: Year | Result (header_status=gfm)\n[U5] | 2031 | 5 |"
    for unit, start, end in spans:
        assert text[start:end].endswith(f"[{unit.unit_id}] {render_unit(unit, page)}")
    assert render_units(selected, page, include_ids=False) == text.replace("[U1] ", "").replace(
        "[U5] ", ""
    )


def test_cap_keeps_whole_units_hash_and_non_ascii_character_offsets():
    first, second = "μ" * (PAGE_CHAR_LIMIT // 2), "β" * PAGE_CHAR_LIMIT
    text = f"{first}\n\n{second}\n\nlast"
    page = revision(text)
    assert page.content == text and page.raw_chars == len(text)
    assert page.exact_content_sha256 == hashlib.sha256(text.encode()).hexdigest()
    assert [text[u.start : u.end] for u in page.units] == [f"{first}\n"]
    assert page.completeness_status == "truncated"
    assert page.truncated_at_chars == len(first) + 1
    assert page.dropped_units == 2


def test_complete_page_keeps_every_unit():
    page = revision(DOCUMENT)
    assert page.completeness_status == "complete" and page.truncated_at_chars is None
    assert page.dropped_units == 0 and page.units == segment(DOCUMENT)


def test_raw_bound_drops_the_possibly_partial_last_unit(monkeypatch):
    monkeypatch.setattr("groundmark.evidence_units.RAW_CHAR_LIMIT", 10)
    page = revision("one\n\ntwo two\n\nthree")
    assert page.content == "one\n\ntwo t" and page.raw_chars == 19
    assert [page.content[u.start : u.end] for u in page.units] == ["one\n"]
    assert page.completeness_status == "truncated" and page.truncated_at_chars == 4


def test_coverage_failure_falls_back_to_exact_blocks(monkeypatch, caplog):
    monkeypatch.setattr("groundmark.evidence_units._segment", lambda _: [])
    text = "α\nβ\n\nγ"
    units = segment(text)
    assert coverage_ok(text, units)
    assert [(u.type, text[u.start : u.end]) for u in units] == [("block", "α\nβ\n"), ("block", "γ")]
    assert "Evidence segmentation failed" in caplog.text
