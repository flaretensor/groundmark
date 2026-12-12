import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from groundmark.eval.frames import ROOT, evaluation_directory
from groundmark.eval.runner import question_record
from groundmark.evidence_units import EvidenceCoverageError, SourceRevision, make_revision
from groundmark.models import Claim, Source
from groundmark.sources import canonical_url

ARTIFACTS = Path(".artifacts")
LEGACY_CHECKPOINTS = Path(".cache/checkpoints.sqlite")


@dataclass
class StoredAnswer:
    run_id: str
    arm: str
    question: str
    date: str
    sources: list[Source]
    claims: list[Claim]
    sentences: list[list[str]]
    revisions: dict[str, SourceRevision]
    pages: dict[str, int]


def _checkpoint(directory: Path, run_id: str) -> tuple[dict, str]:
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    serde = JsonPlusSerializer()
    for path in (directory / "checkpoints.sqlite", LEGACY_CHECKPOINTS):
        if not path.is_file():
            continue
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            last = db.execute(
                "SELECT type,checkpoint FROM checkpoints WHERE thread_id=? "
                "ORDER BY checkpoint_id DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if last is None:
                continue
            first = db.execute(
                "SELECT type,checkpoint FROM checkpoints WHERE thread_id=? "
                "ORDER BY checkpoint_id LIMIT 1",
                (run_id,),
            ).fetchone()
            date = datetime.fromisoformat(serde.loads_typed(first)["ts"]).astimezone(UTC).date()
            return serde.loads_typed(last)["channel_values"], date.isoformat()
    raise ValueError("A FRAMES run is missing its stored checkpoint")


def _revisions(run: Path) -> tuple[dict[str, SourceRevision], dict[str, int]]:
    import pyarrow.parquet as pq

    run_row = pq.read_table(run / "run.parquet", columns=["sources"]).to_pylist()[0]
    extracts = defaultdict(list)
    raw = run / "raw_tavily.json"
    for event in json.loads(raw.read_bytes()) if raw.is_file() else ():
        if event["operation"] == "extract":
            for item in event["response"].get("results", []):
                url = canonical_url(item.get("url", ""))
                if url and isinstance(item.get("raw_content"), str):
                    extracts[url].append(item["raw_content"])

    units = defaultdict(list)
    path = run / "units.parquet"
    if path.is_file():
        columns = ["source_id", "revision_sha256", "unit_id", "start", "end"]
        for row in pq.read_table(path, columns=columns).to_pylist():
            units[row["source_id"], row["revision_sha256"]].append(
                (row["unit_id"], row["start"], row["end"])
            )

    revisions = {}
    counts = Counter()
    for row in run_row["sources"]:
        digest = row["revision_sha256"]
        if not digest:
            continue
        url = row["canonical_url"]
        source_id = row["source_id"]
        for text in extracts[url]:
            try:
                revision = make_revision(
                    source_id, text, row["page_retrieved_at"], row["extraction_method"], url=url
                )
            except EvidenceCoverageError:
                continue
            offsets = [(unit.unit_id, unit.start, unit.end) for unit in revision.units]
            if (
                revision.exact_content_sha256 == digest
                and offsets == units[source_id, digest]
                and offsets
            ):
                revisions[url] = revision
                counts["kept"] += 1
                break
        else:
            counts["excluded"] += 1
            counts["extraction_mismatch" if extracts[url] else "missing_extraction"] += 1
    return revisions, dict(counts)


def _stored_answer(directory: Path, run_id: str, arm: str) -> StoredAnswer:
    if str(UUID(run_id)) != run_id:
        raise ValueError("Invalid stored FRAMES run ID")
    run = directory / "runs" / run_id
    if not run.is_dir():
        run = ARTIFACTS / "runs" / run_id
    state, date = _checkpoint(directory, run_id)
    synthesis = state.get("synthesis", {})
    if "sentences" in synthesis:
        claim_records = [c for sentence in synthesis["sentences"] for c in sentence["claims"]]
    else:
        claim_records = synthesis.get("claims", [])
    claims = [Claim.model_validate(row) for row in claim_records]
    sentences = [sentence["claim_ids"] for sentence in state["result"].get("sentences", [])]
    selected = set(state.get("synthesis_sources", ()))
    sources = [
        Source.model_validate(row)
        for row in state.get("sources", [])
        if row["source_id"] in selected
    ]
    revisions, pages = _revisions(run)
    return StoredAnswer(
        run_id, arm, state["question"], date, sources, claims, sentences, revisions, pages
    )


def stored_answers(stage: str, evaluation: str) -> tuple[list[StoredAnswer], int]:
    directory = evaluation_directory(ROOT, stage, evaluation)
    if not (directory / "evaluation.json").is_file():
        raise ValueError("No such FRAMES evaluation")
    answers = []
    without_run = 0
    try:
        plan = json.loads((directory / "evaluation.json").read_bytes())["plan"]
        for question_id in plan["question_ids"]:
            record = json.loads(question_record(directory, question_id).read_bytes())
            for arm in plan["arms"]:
                run_id = record["arms"][arm].get("run_id")
                if run_id:
                    answers.append(_stored_answer(directory, run_id, arm))
                else:
                    without_run += 1
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
        raise ValueError("Stored FRAMES research records are incomplete or invalid") from None
    return answers, without_run
