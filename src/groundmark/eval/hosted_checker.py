import hashlib
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from time import perf_counter_ns

from groundmark.budget import Amount, SpendLedger
from groundmark.config import Credentials, Settings
from groundmark.eval.checker_analysis import SUBSETS, read_local_receipts
from groundmark.eval.checker_metrics import checker_metrics, paired_checker_differences
from groundmark.eval.checkers import FACTCG, druid_dev, write_predictions
from groundmark.eval.runner import COMBINED, ROOT, stage_lock
from groundmark.evidence_units import EvidenceCoverageError, make_revision
from groundmark.models import Claim, Source, TokenUsage
from groundmark.nli import NLI_LABELS
from groundmark.pricing import MODEL, NANOS_PER_DOLLAR, PRICES
from groundmark.providers import (
    Completion,
    CompletionRequest,
    LLMClient,
    NebiusClient,
    ProviderFailure,
)
from groundmark.runtime import GENERATOR_MAX_TOKENS, RECOMMENDED_SAMPLING, Calls
from groundmark.sources import private_json
from groundmark.telemetry import RunTelemetry
from groundmark.verification import SYSTEM, NebiusVerifier, VerificationEvidence

STAGE = "druid-product-dev"
EXPERIMENT = "groundmark-product-verifier-druid-dev"
LIMIT = Amount(nanos=3 * NANOS_PER_DOLLAR)
PROJECTION_LIMIT_NANOS = 2_700_000_000
RESAMPLES = 10_000
CALL_LIMIT = 2_000
PREFLIGHT = 20
WORKERS = 4
FATAL = {"auth", "forbidden", "paid_balance", "credits"}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def claim_date(value: str) -> str:
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        return ""


class CachedPair:
    def __init__(self, path: Path, llm: LLMClient, credentials: Credentials):
        self.path = path
        self.llm = llm
        self.credentials = credentials
        self.response: dict = {"state": "pending", "attempts": []}

    def complete(self, request: CompletionRequest) -> Completion:
        attempt = {"estimated_input": request.estimated_input(), "max_output": request.max_tokens}
        self.response["attempts"].append(attempt)
        private_json(self.path, self.response)
        try:
            completion = self.llm.complete(request)
        except ProviderFailure as error:
            attempt.update(error=error.kind, http_status=error.status)
            raise
        else:
            usage = completion.usage
            attempt.update(
                content=self.credentials.redact(completion.content),
                finish_reason=completion.finish_reason,
                usage=usage.model_dump() if usage is not None else None,
            )
            return completion
        finally:
            private_json(self.path, self.response)


def evaluate_pair(
    row: dict,
    path: Path,
    row_run: str,
    llm: LLMClient,
    credentials: Credentials,
    settings: Settings,
    ledger: SpendLedger,
) -> dict:
    cache = CachedPair(path, llm, credentials)
    if path.exists():
        return json.loads(path.read_bytes())
    started = perf_counter_ns()
    today = claim_date(row["claim_date"])
    cache.response.update(row_id=row["id"], group=row["group"], question="", today=today)
    private_json(path, cache.response)

    text = credentials.redact(row["evidence"])
    claim = Claim(claim_id="C1", text=credentials.redact(row["claim"]), source_ids=["S1"])
    source = Source(
        source_id="S1", url="", title="", content=text, retrieved_at="", query="", round_index=0
    )
    try:
        revision = make_revision(source.source_id, text, "", extraction_method="druid")
    except EvidenceCoverageError:
        evidence = VerificationEvidence(None, [], failure_status="evidence_unavailable")
    else:
        evidence = VerificationEvidence(revision, [unit.unit_id for unit in revision.units])
    telemetry = RunTelemetry("")
    try:
        calls = Calls(
            settings=settings,
            credentials=credentials,
            ledger=ledger,
            run_id=row_run,
            limit=LIMIT,
            telemetry=telemetry,
            llm=cache,
            search_client=None,
        )
        pair = NebiusVerifier(calls).verify_source(
            [claim], source, evidence, question="", today=today
        )[0]
        errors = [error.model_dump(exclude_none=True) for error in calls.errors]
        cache.response.update(
            state="completed",
            pair=pair.model_dump(),
            errors=errors,
            latency_ms=(perf_counter_ns() - started) / 1_000_000,
        )
        private_json(path, cache.response)
        return cache.response
    finally:
        telemetry.close()


def projected_nanos(observed_nanos: int, sampled: int, total: int) -> int:
    return (observed_nanos * total + sampled - 1) // sampled


def _fatal(records: list[dict]) -> str | None:
    if any(record.get("state") == "pending" for record in records):
        return "previous_attempt_unconfirmed"
    for record in records:
        for error in record.get("errors", []):
            if error["kind"] in FATAL:
                return "provider_" + error["kind"]
    return None


def _ordered_pairs(rows: list[dict]) -> list[dict]:
    ordered = list(rows)
    random.Random(42).shuffle(ordered)
    return ordered


def collect(
    rows: list[dict],
    directory: Path,
    ledger: SpendLedger,
    llm: LLMClient,
    credentials: Credentials,
    settings: Settings,
) -> tuple[list[dict], dict, str]:
    ordered = _ordered_pairs(rows)
    pairs = directory / "pairs"
    previously_reserved = ledger.scope_run_ids()
    projection_file = directory / "preflight.json"
    projection = {}

    def run(row: dict) -> dict:
        key = digest(row["id"])
        path = pairs / f"{key}.json"
        row_run = f"{directory.name}:{key}"
        if row_run in previously_reserved and not path.exists():
            return {"state": "pending", "row_id": row["id"]}
        return evaluate_pair(row, path, row_run, llm, credentials, settings, ledger)

    records = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for index in range(0, len(ordered), WORKERS):
            records.extend(pool.map(run, ordered[index : index + WORKERS]))
            reason = _fatal(records[-WORKERS:])
            if reason:
                return records, projection, reason
            if ledger.scope_blocked:
                return records, projection, "budget"
            if len(records) == PREFLIGHT:
                if projection_file.exists():
                    projection = json.loads(projection_file.read_bytes())
                else:
                    used = ledger.scope_total().nanos
                    projection = {
                        "sampled": PREFLIGHT,
                        "valid": sum(
                            record["pair"]["execution_status"] == "ok" for record in records
                        ),
                        "attempts": ledger.scope_reservations(),
                        "charged_or_reserved_nanos": used,
                        "projected_nanos": projected_nanos(used, PREFLIGHT, len(ordered)),
                    }
                    private_json(projection_file, projection)
                if projection["projected_nanos"] > PROJECTION_LIMIT_NANOS:
                    return records, projection, "preflight_projected_over_budget"
    return records, projection, "finished"


def _usage(records: list[dict], ledger: SpendLedger) -> dict:
    from collections import Counter

    price = PRICES[MODEL]
    attempts = [attempt for record in records for attempt in record.get("attempts", [])]
    counts = TokenUsage()
    charged = 0
    for attempt in attempts:
        if attempt.get("usage") is None:
            continue
        usage = TokenUsage.model_validate(attempt["usage"])
        counts.input += usage.input
        counts.cached_input += usage.cached_input
        counts.output += usage.output
        counts.reasoning += usage.reasoning
        charged += price.cost(usage.input, usage.output, usage.cached_input)
    return {
        "calls": ledger.scope_reservations(),
        "recorded_attempts": len(attempts),
        "retries": sum(max(0, len(record.get("attempts", [])) - 1) for record in records),
        "reported_usage": counts.model_dump(),
        "attempts_without_reported_usage": sum(a.get("usage") is None for a in attempts),
        "estimated_usd_from_reported_usage": charged / NANOS_PER_DOLLAR,
        "estimated_usd_including_unsettled_reservations": ledger.scope_total().nanos
        / NANOS_PER_DOLLAR,
        "errors": dict(
            Counter(error["kind"] for record in records for error in record.get("errors", []))
        ),
        "http_error_codes": dict(
            Counter(
                str(attempt["http_status"]) for attempt in attempts if attempt.get("http_status")
            )
        ),
    }


def _prediction_rows(rows: list[dict], records: list[dict]) -> list[dict]:
    by_id = {row["id"]: row for row in rows}
    predictions = []
    for record in records:
        row = by_id[record["row_id"]]
        pair = record.get("pair") or {}
        execution_status = pair.get("execution_status", "unconfirmed")
        verdict = pair.get("accepted_verdict") if execution_status == "ok" else None
        tokens = TokenUsage()
        for attempt in record.get("attempts", []):
            if attempt.get("usage") is None:
                continue
            for key, value in attempt["usage"].items():
                setattr(tokens, key, getattr(tokens, key) + value)
        predictions.append(
            {
                "row_id": row["id"],
                "group": row["group"],
                "native_gold": row["evidence_stance"],
                "is_gold": row["is_gold"] == "True",
                "verdict": verdict,
                "execution_status": execution_status,
                "reference_integrity": pair.get("reference_integrity"),
                "tokens": tokens.model_dump(),
                "latency_ms": record.get("latency_ms"),
            }
        )
    return predictions


def _comparison_inputs(
    rows: list[dict], dataset: dict, split_sha: str, archived: Path, local_paths: list[Path]
) -> tuple[dict, list[dict], list[dict]]:
    import pyarrow.parquet as pq

    archived_metrics = json.loads((archived / "metrics.json").read_bytes())
    if (
        len(rows) != 1_631
        or archived_metrics["dataset"] != dataset
        or archived_metrics["split_sha256"] != split_sha
        or archived_metrics["preflight_seed"] != 42
        or archived_metrics["model"] != MODEL
    ):
        raise ValueError("The DRUID DEV split differs from the archived hosted run")
    expected = {
        row["id"]: (row["group"], row["evidence_stance"], row["is_gold"] == "True") for row in rows
    }
    pair_files = {p.stem: p for p in (archived / "pairs").glob("*.json")}
    if set(pair_files) != {digest(row_id) for row_id in expected}:
        raise ValueError("The archived hosted run has different DRUID pair IDs")
    for row in rows:
        record = json.loads(pair_files[digest(row["id"])].read_bytes())
        if (
            record["row_id"] != row["id"]
            or record["group"] != row["group"]
            or record["today"] != claim_date(row["claim_date"])
            or record["question"] != ""
        ):
            raise ValueError("The archived hosted run differs in pair groups or dates")

    receipts, local = read_local_receipts(local_paths)
    if FACTCG[0] not in receipts or any(
        receipt["split_sha256"] != split_sha for receipt in receipts.values()
    ):
        raise ValueError("Provide the FactCG receipt for the same DRUID DEV split")
    columns = ("row_id", "group", "native_gold", "is_gold", "prediction")
    hosted = pq.read_table(archived / "predictions.parquet", columns=list(columns)).to_pylist()
    factcg = [{key: row[key] for key in columns} for row in local[FACTCG[0]]]
    archived_ids = [row["row_id"] for row in hosted]
    archived_id_set = set(archived_ids)
    expected_archive_order = [
        row["id"] for row in _ordered_pairs(rows) if row["id"] in archived_id_set
    ]
    if (
        archived_ids != expected_archive_order
        or len(hosted) != archived_metrics["valid_pairs"]
        or {row["row_id"] for row in factcg} != set(expected)
        or any(
            expected.get(row["row_id"]) != (row["group"], row["native_gold"], row["is_gold"])
            for row in hosted + factcg
        )
    ):
        raise ValueError("The checker predictions differ in DRUID pair IDs or gold labels")
    return archived_metrics, hosted, factcg


def _compare(predictions: list[dict], hosted: list[dict], factcg: list[dict]) -> dict:
    from collections import Counter

    output = {}
    for subset, is_gold in SUBSETS.items():
        selected = [row for row in predictions if row["is_gold"] == is_gold]
        if not selected:
            continue
        statuses = Counter(row["execution_status"] for row in selected)
        current = [
            {
                **row,
                "prediction": NLI_LABELS.index(row["verdict"])
                if row["verdict"] is not None
                else len(NLI_LABELS),
            }
            for row in selected
        ]
        output[subset] = {
            "execution_statuses": dict(statuses),
            "passages": checker_metrics(current, ternary=True, resamples=RESAMPLES),
            "paired_differences": {},
        }
        for name, baseline, ternary in (
            ("archived_hosted", hosted, True),
            ("factcg", factcg, False),
        ):
            by_id = {row["row_id"]: row for row in baseline}
            common = [row for row in current if row["row_id"] in by_id]
            if common:
                output[subset]["paired_differences"][name] = paired_checker_differences(
                    common,
                    [by_id[row["row_id"]] for row in common],
                    ternary=ternary,
                    resamples=RESAMPLES,
                )
    return output


def _mlflow(uri: str, result: dict, path: Path) -> None:
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    run_id = client.create_run(experiment_id, run_name=path.parent.name).info.run_id
    try:
        for key in ("model", "commit", "split_sha256", "prompt_sha256", "stop_reason"):
            client.log_param(run_id, key, result[key])
        client.log_metric(run_id, "calls", result["usage"]["calls"])
        client.log_metric(run_id, "valid_pairs", result["valid_pairs"])
        client.log_metric(
            run_id,
            "estimated_usd",
            result["usage"]["estimated_usd_including_unsettled_reservations"],
        )
        client.log_artifact(run_id, str(path))
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise


def run_hosted(local_receipts: list[Path], archived_receipt: Path, mlflow_uri: str) -> dict:
    os.environ["TAVILY_API_KEY"] = ""
    os.environ["GROUNDMARK_DISABLE_TAVILY"] = "1"
    rows, manifest, split_sha = druid_dev()
    dataset = manifest["dataset"]
    archived, hosted, factcg = _comparison_inputs(
        rows, dataset, split_sha, archived_receipt, local_receipts
    )

    settings = Settings(_env_file=None)
    if settings.resolved_checker_model != MODEL:
        raise ValueError("The configured checker model differs from the product verifier")
    temperature, top_p = RECOMMENDED_SAMPLING[MODEL]
    base = ROOT / STAGE
    ledger = SpendLedger(
        base / "spend_ledger.jsonl",
        COMBINED,
        scope=STAGE,
        scope_limit=LIMIT,
        scope_call_limit=CALL_LIMIT,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {
        "dataset": dataset,
        "split_sha256": split_sha,
        "model": MODEL,
        "prompt_sha256": digest(SYSTEM),
        "question": "Empty string for every row",
        "current_date": "ISO DRUID claim_date (fact-check publication date), or empty if invalid",
        "temperature": temperature,
        "top_p": top_p,
        "thinking": True,
        "max_completion_tokens": GENERATOR_MAX_TOKENS,
        "require_evidence_refs": settings.require_evidence_refs,
        "timeout_seconds": settings.thinking_on_timeout,
        "preflight_seed": 42,
        "archived_run": archived_receipt.name,
        "archived_commit": archived["commit"],
        "commit": commit,
    }
    run_id = digest(json.dumps(config, sort_keys=True))[:32]
    directory = base / run_id
    with stage_lock(base):
        if any(
            path.is_dir() and path.name != "mlruns" and path != directory for path in base.iterdir()
        ):
            raise ValueError(
                "Product verifier DEV already has a run under a different configuration"
            )
        private_json(directory / "config.json", config)
        credentials = Credentials.load(nebius_only=True)
        key = credentials.nebius.get_secret_value()
        if not key:
            raise ValueError("Missing Nebius credentials")
        client = NebiusClient(key)
        try:
            records, projection, stop = collect(
                rows, directory, ledger, client, credentials, settings
            )
        finally:
            client.close()
        predictions = _prediction_rows(rows, records)
        if predictions:
            write_predictions(directory / "predictions.parquet", predictions)
        result = {
            **config,
            "stop_reason": stop,
            "preflight": projection,
            "eligible": len(rows),
            "valid_pairs": sum(row["execution_status"] == "ok" for row in predictions),
            "failed_pairs": sum(
                row["execution_status"] not in {"ok", "invalid_reference"} for row in predictions
            ),
            "invalid_references": sum(
                row["execution_status"] == "invalid_reference" for row in predictions
            ),
            "rows_processed": len(records),
            "usage": _usage(records, ledger),
            "metrics": _compare(predictions, hosted, factcg),
        }
        private_json(directory / "metrics.json", result)
        if mlflow_uri:
            _mlflow(mlflow_uri, result, directory / "metrics.json")
        return {
            "path": str(directory),
            "stop_reason": stop,
            "preflight": projection,
            "valid_pairs": result["valid_pairs"],
            "failed_pairs": result["failed_pairs"],
            "invalid_references": result["invalid_references"],
            "rows_processed": result["rows_processed"],
            "usage": result["usage"],
        }
