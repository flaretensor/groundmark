import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

from groundmark.budget import BudgetRefused, SpendLedger, usd_amount
from groundmark.config import Credentials, Settings
from groundmark.eval.frames import current_commit
from groundmark.eval.frames_storage import StoredAnswer, stored_answers
from groundmark.eval.mlflow_log import log_metrics_artifact
from groundmark.eval.runner import COMBINED, ROOT, stage_lock
from groundmark.evidence import (
    CrossEncoderReranker,
    check_claims,
    load_cross_encoder,
    verification_sources,
)
from groundmark.graph import GraphContext
from groundmark.providers import NebiusClient, ProviderFailure
from groundmark.runtime import Calls
from groundmark.sources import private_json
from groundmark.telemetry import RunTelemetry
from groundmark.verification import NebiusVerifier, aggregate, sentence_status

CHECK_ROOT = Path(".artifacts/frames-check")
NUMBERS = re.compile(r"(?u)\d+(?:[.,:/-]\d+)*")
STOP_KINDS = {"auth", "forbidden", "paid_balance"}
CAUSES = (
    "i_no_cited_page",
    "ii_numbers_not_in_one_unit",
    "iii_numeric_unit_not_exposed",
    "iv_other",
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class CheckCalls(Calls):
    stop_reason = None

    def error(self, stage, error, retried=False):
        if isinstance(error, BudgetRefused):
            self.stop_reason = self.stop_reason or "budget"
        elif error.kind in STOP_KINDS:
            self.stop_reason = self.stop_reason or error.kind
        super().error(stage, error, retried)

    def _request(self, *args, **kwargs):
        if self.stop_reason == "budget":
            raise BudgetRefused(kind="usd")
        if self.stop_reason:
            raise ProviderFailure("nebius", self.stop_reason)
        return super()._request(*args, **kwargs)


class MeasuredReranker(CrossEncoderReranker):
    def __init__(self):
        self.calls = []
        self.lock = Lock()

    def score(self, query, windows):
        scores = super().score(query, windows)
        record = {
            "query_sha256": _sha(query),
            "windows": [
                {
                    "unit_ids": window.unit_ids,
                    "text_sha256": _sha(window.text),
                    "score": float(score),
                }
                for window, score in zip(windows, scores, strict=True)
            ],
        }
        with self.lock:
            self.calls.append(record)
        return scores


def continued_ledger(scope, cap):
    path = CHECK_ROOT / "spend_ledger.jsonl"
    with stage_lock(CHECK_ROOT):
        if not path.exists():
            source = ROOT / "spend_ledger.jsonl"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out:
                if source.is_file():
                    out.write(source.read_bytes())
    return SpendLedger(path, COMBINED, scope=scope, scope_limit=cap)


def _cause(claim, evidence):
    read = [evidence[sid] for sid in claim.source_ids if sid in evidence and evidence[sid].revision]
    if not read:
        return CAUSES[0], set()
    numbers = set(NUMBERS.findall(claim.text))
    if numbers:
        relevant = [
            (item, unit.unit_id)
            for item in read
            for unit in item.revision.units
            if numbers.issubset(NUMBERS.findall(item.revision.content[unit.start : unit.end]))
        ]
        if not relevant:
            return CAUSES[1], set()
        if not any(unit_id in item.exposed_unit_ids for item, unit_id in relevant):
            return CAUSES[2], set()
    return CAUSES[3], {item.revision.source_id for item in read}


def check_answer(
    answer: StoredAnswer,
    settings: Settings,
    credentials: Credentials,
    client,
    ledger,
    invocation: str,
) -> dict:
    telemetry = RunTelemetry()
    try:
        run_id = f"frames-check:{invocation}:{answer.run_id}"
        calls = CheckCalls(
            settings,
            credentials,
            ledger,
            run_id,
            usd_amount(0, settings.max_usd),
            telemetry,
            client,
            None,
            embedder=client,
        )
        reranker = MeasuredReranker()
        context = GraphContext(
            calls,
            NebiusVerifier(calls),
            settings.max_searches,
            False,
            answer.date,
            revisions=answer.revisions,
            reranker=reranker,
        )
        sources = verification_sources(answer.sources, answer.claims, context)
        result = check_claims(answer.claims, sources, answer.question, context, [])
        by_claim = defaultdict(list)
        for pair in result.pairs:
            by_claim[pair.claim_id].append(pair)
        claims = {
            claim.claim_id: aggregate(claim, by_claim[claim.claim_id]) for claim in answer.claims
        }
        _, spans = telemetry.collect()
        embedding_calls = sum(span.name == "nebius.embedding" for span in spans)
        causes = Counter()
        cited_verdicts = Counter()
        uncited_support = 0
        for cid, row in claims.items():
            if row.status == "supported":
                supporters = [
                    pair
                    for pair in row.pairs
                    if pair.execution_status == "ok" and pair.accepted_verdict == "supports"
                ]
                uncited_support += bool(supporters) and not any(pair.cited for pair in supporters)
            if row.status in {"not_enough_evidence", "not_checked"}:
                cause, cited_read = _cause(row.claim, result.evidence)
                causes[cause] += 1
                if cited_read:
                    cited_verdicts.update(
                        pair.accepted_verdict
                        if pair.execution_status == "ok"
                        else pair.execution_status
                        for pair in row.pairs
                        if pair.source_id in cited_read
                    )

        pairs = []
        for pair in result.pairs:
            revision = result.evidence[pair.source_id].revision
            pairs.append(
                {
                    "claim_id": pair.claim_id,
                    "source_id": pair.source_id,
                    "execution_status": pair.execution_status,
                    "verdict": pair.accepted_verdict,
                    "cited": pair.cited,
                    "exposed_unit_ids": pair.exposed_unit_ids,
                    "revision_unit_count": len(revision.units) if revision else 0,
                    "reference_count": len(pair.evidence_refs),
                }
            )
        return {
            "run_id": answer.run_id,
            "arm": answer.arm,
            "pairs": pairs,
            "claim_statuses": {cid: row.status for cid, row in claims.items()},
            "sentence_statuses": [sentence_status(ids, claims) for ids in answer.sentences],
            "causes": dict(causes),
            "iv_cited_verdicts": dict(cited_verdicts),
            "uncited_support": uncited_support,
            "pages": answer.pages,
            "selection_ms": result.selection_ms,
            "verifier_ms": result.verifier_ms,
            "wall_ms": result.wall_ms,
            "embedding_calls": embedding_calls,
            "cross_encoder_pairs": sum(len(item["windows"]) for item in reranker.calls),
            "cross_encoder": reranker.calls,
            "tokens": calls.tokens.model_dump(),
            "estimated_usd": calls.spent.nanos / 1e9,
            "stop_reason": calls.stop_reason,
        }
    finally:
        telemetry.close()


def _summary(rows, planned, skipped):
    pairs, claims, sentences, causes, verdicts, pages = (Counter() for _ in range(6))
    for row in rows:
        pairs.update(pair["execution_status"] for pair in row["pairs"])
        claims.update(row["claim_statuses"].values())
        sentences.update(row["sentence_statuses"])
        causes.update(row["causes"])
        verdicts.update(row["iv_cited_verdicts"])
        pages.update(row["pages"])
    return {
        "runs_planned": planned,
        "runs_checked": len(rows),
        "arms_without_runs": skipped,
        "pairs_by_execution": dict(pairs),
        "claim_statuses": dict(claims),
        "sentence_statuses": dict(sentences),
        "uncited_only_support": sum(row["uncited_support"] for row in rows),
        "causes": {cause: causes[cause] for cause in CAUSES},
        "iv_cited_verdicts": dict(verdicts),
        "page_checks": dict(pages),
    }


def _log(output):
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    summary = json.loads((output / "summary.json").read_bytes())
    receipt = json.loads((output / "receipt.json").read_bytes())
    return log_metrics_artifact(
        (CHECK_ROOT / "mlruns").resolve().as_uri(),
        "groundmark-frames-check",
        output / "summary.json",
        {"commit": receipt["commit"], "evaluation": receipt["evaluation"]},
        {"runs_checked": summary["runs_checked"], "estimated_usd": receipt["estimated_usd"]},
    )


def _log_in_eval_environment(output):
    if find_spec("mlflow") is not None:
        return _log(output)
    return subprocess.check_output(
        [str(Path(".venv/bin/python").absolute()), "-m", __name__, str(output)], text=True
    ).strip()


def run_check(stage: str, evaluation: str, name: str, usd: Decimal) -> bool:
    commit = current_commit()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError("Invalid FRAMES check name")
    if not usd.is_finite() or usd_amount(0, usd).nanos <= 0:
        raise ValueError("FRAMES check requires a positive USD cap")

    answers, skipped = stored_answers(stage, evaluation)
    output = CHECK_ROOT / name
    output.mkdir(mode=0o700, parents=True)
    cap = usd_amount(0, usd)
    ledger = continued_ledger(f"frames-check:{name}", cap)
    settings = Settings(_env_file=None, reranker="cross-encoder")
    credentials = Credentials.load(nebius_only=True)
    key = credentials.nebius.get_secret_value()
    if not key:
        raise ValueError("Missing Nebius credentials")
    load_cross_encoder()
    client = NebiusClient(key)
    rows = []
    stop = None
    try:
        for answer in answers:
            row = check_answer(answer, settings, credentials, client, ledger, name)
            rows.append(row)
            private_json(output / "runs" / f"{answer.run_id}.json", row)
            stop = row["stop_reason"] or ("budget" if ledger.scope_blocked else None)
            if stop:
                break
    finally:
        client.close()
    summary = _summary(rows, len(answers), skipped)
    receipt = {
        "commit": commit,
        "stage": stage,
        "evaluation": evaluation,
        "scope": ledger.scope,
        "cap_usd": cap.nanos / 1e9,
        "estimated_usd": ledger.scope_total().nanos / 1e9,
        "tavily_credits": 0,
        "calls": ledger.scope_reservations(),
        "unsettled": ledger.scope_unsettled(),
        "stop_reason": stop,
    }
    private_json(output / "summary.json", summary)
    private_json(output / "receipt.json", receipt)
    receipt["mlflow_run_id"] = _log_in_eval_environment(output)
    private_json(output / "receipt.json", receipt)
    print(json.dumps({"summary": summary, "receipt": receipt}))
    return bool(stop)


if __name__ == "__main__":
    print(_log(Path(sys.argv[1])))
