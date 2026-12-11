import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from groundmark.budget import usd_amount
from groundmark.sources import canonical_url

ROOT = Path(".artifacts/eval")
COMBINED = usd_amount(720, 4)
EXCLUSIONS = ("huggingface.co", "kaggle.com")


@dataclass(frozen=True)
class Question:
    dataset: str
    native_id: str
    text: str
    gold: str
    seal_0: bool = False

    @property
    def id(self) -> str:
        return f"{self.dataset}:{self.native_id}"


def result_paths(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.glob("*.json")
        if path.name not in {"evaluation.json", "report.json"}
    )


def question_record(directory: Path, question_id: str) -> Path:
    return directory / f"{hashlib.sha256(question_id.encode()).hexdigest()}.json"


def missing_arm_runs(directory: Path, question_ids: list[str], arms: tuple[str, ...]) -> int:
    missing = 0
    for identifier in question_ids:
        path = question_record(directory, identifier)
        available = json.loads(path.read_bytes())["arms"] if path.is_file() else {}
        missing += sum(arm not in available for arm in arms)
    return missing


@contextmanager
def stage_lock(directory: Path):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def source_flags(content: str, question: str, gold: str, patterns: tuple[str, ...]) -> set[str]:
    flags = {pattern for pattern in patterns if pattern in content}
    if question and gold and question in content and gold in content:
        flags.add("question_and_gold")
    return flags


def flags_for(
    sources: list[dict],
    question: Question,
    receipts: list[dict],
    patterns: tuple[str, ...],
) -> list[dict]:
    contents = {}
    for receipt in receipts:
        for item in receipt["response"].get("results", []):
            if isinstance(item, dict) and isinstance(item.get("url"), str):
                url = canonical_url(item["url"])
                if url:
                    contents.setdefault(url, []).append(
                        str(item.get("raw_content") or item.get("content") or "")
                    )
    flagged = []
    for source in sources:
        evidence = [source["content"], *source.get("page_parts", [])]
        evidence.extend(contents.get(canonical_url(source["url"]), []))
        flags = source_flags("\n\n".join(evidence), question.text, question.gold, patterns)
        if flags:
            flagged.append({"source_id": source["source_id"], "flags": sorted(flags)})
    return flagged
