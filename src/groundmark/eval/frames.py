"""FRAMES evaluation: does model-directed search beat a matched single search?

Each question runs through independent arms that share the generator, the synthesis prompt,
the extraction cap and the evidence selection. They differ only in how evidence is found:

A0  no search: the generator answers from its own knowledge (diagnostic only)
A1  one search whose query is the request text, then optional extraction (baseline)
A2  one search whose query the agent writes, then optional extraction (rephrasing)
A3  the agent loop with up to three searches (iteration)
A4  the FRAMES reference Wikipedia pages, extracted and ranked (diagnostic)

The arms follow different trajectories, so a paired difference compares two policies end to
end; it does not by itself attribute the gap to one component. A4 is not an upper bound: its
evidence is a few ranked windows of each reference page, and other pages can also answer.
"""

import ast
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from groundmark.budget import Amount, BudgetRefused, SpendLedger, usd_amount
from groundmark.config import Credentials, Settings
from groundmark.eval.datasets import FRAMES
from groundmark.eval.runner import EXCLUSIONS, Question, flags_for, stage_lock
from groundmark.eval.splits import SPLITS
from groundmark.models import ResearchResult, StrictOutput
from groundmark.providers import LLMClient, NebiusClient, ProviderFailure
from groundmark.research import ResearchFailure, ResearchRunner
from groundmark.runtime import Calls
from groundmark.sources import private_json
from groundmark.telemetry import RunTelemetry
from groundmark.verification import plain_claim_text

ROOT = Path(".artifacts/eval/frames")
STAGES = ("smoke", "dev", "test")
ARMS = ("A0", "A1", "A2", "A3", "A4")
ARM_LABELS = {
    "A0": "no search",
    "A1": "one search, request text as query",
    "A2": "one search, agent-written query",
    "A3": "agent loop, up to three searches",
    "A4": "reference Wikipedia pages",
}
COMMON = {
    "answer_mode": "synthesized",
    "verify_claims": False,
    "exclude_domains": EXCLUSIONS,
    "use_cache": False,
}
ARM_SETTINGS = {
    "A1": {"first_query": "question", "max_searches": 1},
    "A2": {"first_query": "model", "max_searches": 1},
    "A3": {"first_query": "model", "max_searches": 3},
    "A4": {"first_query": "model", "max_searches": 1},
}
LEAK_PATTERNS = ("frames-benchmark", "google/frames")
# Guard for the whole FRAMES protocol, not spending authority. It is the upper estimate for
# smoke (60 credits), DEV (550 credits, $4.10) and a 150-question TEST of A1-A3 (1,200
# credits, $9), rounded up. Each live stage also needs an explicit, smaller stage cap.
PROTOCOL_LIMIT = usd_amount(2000, 15)
CLOSED_BOOK_SYSTEM = (
    "Answer the question from your own knowledge; no sources are available. Return a single "
    "JSON object. Give the direct answer first, then as much detail as the question asks for. "
    "If you cannot answer, return an empty answer. Do not output URLs or HTML."
)


class ClosedBookAnswer(StrictOutput):
    answer: str


@dataclass(frozen=True)
class FramesQuestion:
    native_id: int
    text: str
    gold: str
    reasoning_types: tuple[str, ...]
    gold_links: tuple[str, ...]

    @property
    def id(self) -> str:
        return f"frames:{self.native_id}"


def wiki_key(url: str) -> str | None:
    """Normalize a Wikipedia article URL to language/title; None for other URLs."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if not host.endswith(".wikipedia.org"):
        return None
    language = host.removesuffix(".wikipedia.org").split(".")[0]
    if parts.path.startswith("/wiki/"):
        title = parts.path[len("/wiki/") :]
    elif parts.path == "/w/index.php":
        title = (parse_qs(parts.query).get("title") or [""])[0]
    else:
        return None
    title = unquote(title).replace(" ", "_").strip("_")
    if not title or title.startswith("Special:"):
        return None
    return f"{language}/{title[:1].upper()}{title[1:]}"


def frames_questions(stage: str, splits: Path = SPLITS) -> list[FramesQuestion]:
    manifest = json.loads((splits / "frames.json").read_bytes())
    if manifest["dataset"] != FRAMES.manifest():
        raise ValueError("FRAMES frozen manifest does not match its pin")
    ids = manifest[stage]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated FRAMES split IDs")
    index = {}
    for row in FRAMES.read():
        links = ast.literal_eval(row["wiki_links"])
        if not isinstance(links, list) or not all(isinstance(link, str) for link in links):
            raise ValueError("Unexpected FRAMES wiki_links value")
        native = int(row[""])
        index[native] = FramesQuestion(
            native,
            row["Prompt"],
            row["Answer"],
            tuple(row["reasoning_types"].split(" | ")),
            tuple(links),
        )
    return [index[identifier] for identifier in ids]


def stage_ledger(root: Path, stage: str, cap: Amount) -> SpendLedger:
    if cap.exceeds(PROTOCOL_LIMIT):
        raise ValueError("Stage cap exceeds the FRAMES protocol limit")
    return SpendLedger(
        root / "spend_ledger.jsonl", PROTOCOL_LIMIT, scope=f"frames-{stage}", scope_limit=cap
    )


def gold_recall(question: FramesQuestion, urls: list[str]) -> dict:
    gold = {key for link in question.gold_links if (key := wiki_key(link))}
    found = {key for url in urls if (key := wiki_key(url))}
    hits = gold & found
    return {
        "gold_pages": len(gold),
        "unmatchable_gold_links": len(question.gold_links) - len(gold),
        "hits": len(hits),
        "recall": len(hits) / len(gold) if gold else None,
    }


def _flags(question: FramesQuestion, sources: list[dict], receipts: list[dict]) -> list[dict]:
    probe = Question("frames", str(question.native_id), question.text, question.gold)
    return flags_for(sources, probe, receipts, LEAK_PATTERNS)


def research_arm(name: str, question: FramesQuestion, runner: ResearchRunner) -> dict:
    captured: dict = {}

    def capture(state, context):
        captured["flags"] = _flags(
            question, state.get("sources", []), context.calls.tavily_receipts
        )
        return None

    started = perf_counter_ns()
    try:
        outcome = runner.run(
            question.text,
            eval_question_id=question.id,
            eval_arm=f"frames-{name}",
            eval_hook=capture,
            oracle_urls=list(question.gold_links) if name == "A4" else None,
        )
    except ResearchFailure as error:
        return {
            "answer": "",
            "abstain": True,
            "grade": None,
            "stop_reason": str(error),
            "processing_ms": (perf_counter_ns() - started) / 1_000_000,
            "flagged_sources": [],
        }
    return _research_record(name, question, outcome, captured.get("flags", []), started)


def _research_record(
    name: str, question: FramesQuestion, outcome: ResearchResult, flags: list[dict], started: int
) -> dict:
    trace = outcome.trace
    answer = plain_claim_text(outcome.summary)
    discovered = [source.url for source in outcome.sources]
    acquired = [source.url for source in outcome.sources if source.evidence_scope == "page"]
    return {
        "answer": answer,
        "abstain": not answer,
        "grade": None,
        "run_id": trace.run_id,
        "stop_reason": trace.stop_reason,
        "queries": [query for round_ in trace.rounds for query in round_.queries],
        "searches": len(trace.rounds),
        "extract_calls": sum(
            step.action == "extract" and step.status == "executed" for step in trace.trajectory
        ),
        "tavily_credits": trace.tavily_credits,
        "estimated_usd": trace.estimated_usd,
        "total_latency_ms": trace.total_latency_ms,
        "graph_ms": sum(trace.stage_latency_ms.values()) if trace.stage_latency_ms else None,
        "processing_ms": (perf_counter_ns() - started) / 1_000_000,
        "gold_discovered": gold_recall(question, discovered),
        "gold_acquired": gold_recall(question, acquired),
        "errors": [error.model_dump(exclude_none=True) for error in trace.errors],
        "flagged_sources": flags,
        "insufficient_evidence": outcome.insufficient_evidence,
    }


@dataclass
class ClosedBook:
    """A0: the same generator and sampling settings as synthesis, without sources."""

    settings: Settings
    credentials: Credentials
    ledger: SpendLedger
    llm: LLMClient

    def __call__(self, question: FramesQuestion) -> dict:
        started = perf_counter_ns()
        telemetry = RunTelemetry("")
        calls = Calls(
            settings=self.settings,
            credentials=self.credentials,
            ledger=self.ledger,
            run_id=str(uuid4()),
            limit=usd_amount(0, self.settings.max_usd),
            telemetry=telemetry,
            llm=self.llm,
            search_client=None,
        )
        today = datetime.now(UTC).date().isoformat()
        prompt = f"Current date: {today}\nQuestion: {question.text}"
        stop = "completed"
        answer = ""
        try:
            output = calls.structured(
                "closed_book",
                ClosedBookAnswer,
                CLOSED_BOOK_SYSTEM,
                prompt,
                thinking=True,
                temperature=0.6,
            )
            answer = plain_claim_text(self.credentials.redact(output.answer))
        except ProviderFailure as error:
            stop = "truncation" if error.kind == "truncation" else "provider_error"
        except BudgetRefused:
            stop = "budget"
        finally:
            telemetry.close()
        return {
            "answer": answer,
            "abstain": not answer,
            "grade": None,
            "run_id": calls.run_id,
            "stop_reason": stop,
            "searches": 0,
            "tavily_credits": 0,
            "estimated_usd": calls.spent.nanos / 1e9,
            "processing_ms": (perf_counter_ns() - started) / 1_000_000,
            "errors": [error.model_dump(exclude_none=True) for error in calls.errors],
            "flagged_sources": [],
        }


def _plan_path(directory: Path) -> Path:
    return directory / ".started"


def _check_test_plan(directory: Path, plan: dict, resume: bool) -> None:
    path = _plan_path(directory)
    if path.is_file():
        recorded = json.loads(path.read_bytes())
        if not resume:
            raise ValueError("TEST already started; pass --resume with the same plan")
        if recorded != plan:
            raise ValueError("TEST resume plan differs from the recorded plan")
        return
    if resume:
        raise ValueError("No TEST plan to resume")
    if any(directory.glob("*.json")):
        raise ValueError("TEST already has results")
    with path.open("x", encoding="utf-8") as output:
        json.dump(plan, output, sort_keys=True)
    os.chmod(path, 0o600)


def run_frames_stage(
    stage: str,
    questions: list[FramesQuestion],
    arms: tuple[str, ...],
    research: Callable[[str], ResearchRunner],
    closed_book: Callable[[FramesQuestion], dict] | None,
    ledger: SpendLedger,
    *,
    root: Path = ROOT,
    confirm_test: bool = False,
    resume: bool = False,
) -> int:
    """Run missing arms for each question; never repeat an arm that has a record."""
    if not arms or any(arm not in ARMS for arm in arms):
        raise ValueError(f"Arms must be a subset of {ARMS}")
    if "A0" in arms and closed_book is None:
        raise ValueError("A0 requires a closed-book answerer")
    if stage == "test" and not confirm_test:
        raise ValueError("TEST requires --confirm-test")
    directory = root / stage
    completed = 0
    with stage_lock(directory):
        if stage == "test":
            plan = {"arms": list(arms), "question_ids": [q.id for q in questions]}
            _check_test_plan(directory, plan, resume)
        for question in questions:
            path = directory / f"{hashlib.sha256(question.id.encode()).hexdigest()}.json"
            row = (
                json.loads(path.read_bytes())
                if path.is_file()
                else {
                    "question_id": question.id,
                    "dataset": "frames",
                    "question": question.text,
                    "gold": question.gold,
                    "reasoning_types": list(question.reasoning_types),
                    "gold_links": list(question.gold_links),
                    "arms": {},
                }
            )
            for arm in arms:
                if arm in row["arms"] or ledger.scope_blocked:
                    continue
                if arm == "A0":
                    record = closed_book(question)
                else:
                    record = research_arm(arm, question, research(arm))
                record["arm_label"] = ARM_LABELS[arm]
                row["arms"][arm] = record
                private_json(path, row)
                completed += 1
            if ledger.scope_blocked:
                break
    return completed


def arm_settings(settings: Settings, arm: str) -> Settings:
    return settings.model_copy(update={**COMMON, **ARM_SETTINGS[arm]})


def live_arms(settings: Settings, ledger: SpendLedger):
    credentials = Credentials.load()
    if not credentials.nebius.get_secret_value() or not credentials.tavily.get_secret_value():
        raise ResearchFailure("configuration")
    client = NebiusClient(credentials.nebius.get_secret_value())

    def research(arm: str) -> ResearchRunner:
        return ResearchRunner(arm_settings(settings, arm), credentials=credentials, ledger=ledger)

    return research, ClosedBook(settings, credentials, ledger, client), client
