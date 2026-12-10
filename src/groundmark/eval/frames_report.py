"""Summaries for FRAMES arm runs: correctness, cost, latency, retrieval and paired contrasts."""

import json
import re
from collections import Counter
from math import comb, sqrt
from pathlib import Path

import numpy as np

from groundmark.eval.frames import (
    ARM_LABELS,
    ARMS,
    ROOT,
    current_commit,
    evaluation_directory,
    read_evaluation,
    validate_stored_grades,
)
from groundmark.eval.runner import result_paths
from groundmark.sources import private_json

# (treatment, comparison): the policies each paired difference compares.
CONTRASTS = (
    ("A3", "A1", "agent loop vs single search with the request text"),
    ("A2", "A1", "agent-written query vs request text, one search each"),
    ("A3", "A2", "iteration: up to three searches vs one agent-written search"),
    ("A4", "A3", "reference pages vs agent loop"),
    ("A1", "A0", "search vs no search"),
)
# A source ID left in prose, such as "S21 reports", after citation markers are stripped.
SOURCE_ID_TEXT = re.compile(r"\bS\d+\b")
RESAMPLES = 10_000
SEED = 42
Z_ALPHA, Z_BETA = 1.959964, 0.841621  # two-sided alpha 0.05, power 0.8


def had_failure(arm: dict) -> bool:
    return (
        bool(arm.get("research_failure"))
        or arm.get("status") in {"provider_error", "budget"}
        or arm.get("stop_reason")
        in {
            "provider_error",
            "truncation",
            "budget",
            "configuration",
            "invalid_question",
            "incomplete",
            "invalid_cache_entry",
        }
        or any(not error.get("retried") for error in arm.get("errors", []))
    )


def outcome(arm: dict) -> str:
    if not arm.get("answer", "").strip():
        return "failed" if had_failure(arm) else "no_answer"
    return {
        "CORRECT": "correct",
        "INCORRECT": "incorrect",
        "NOT_ATTEMPTED": "not_attempted",
    }.get(arm.get("grade"), "ungraded")


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {"p50": None, "p95": None}
    p50, p95 = np.quantile(values, (0.5, 0.95)).tolist()
    return {"p50": p50, "p95": p95}


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def arm_summary(records: list[dict], planned: int | None = None) -> dict:
    counts = Counter(outcome(record) for record in records)
    n = len(records)
    planned = n if planned is None else planned
    missing = planned - n
    attempted = counts["correct"] + counts["incorrect"]
    acquired = [r["gold_acquired"]["recall"] for r in records if r.get("gold_acquired")]
    discovered = [r["gold_discovered"]["recall"] for r in records if r.get("gold_discovered")]
    return {
        "n": n,
        "planned": planned,
        "completed": n,
        "missing": missing,
        "counts": {
            key: counts[key]
            for key in ("correct", "incorrect", "not_attempted", "no_answer", "failed", "ungraded")
        },
        "answers_after_failure": sum(
            bool(r.get("answer", "").strip()) and had_failure(r) for r in records
        ),
        "correct_rate": counts["correct"] / planned
        if planned and not missing and not counts["ungraded"]
        else None,
        "accuracy_when_attempted": counts["correct"] / attempted if attempted else None,
        "tavily_credits": {
            "total": sum(r.get("tavily_credits", 0) for r in records),
            "mean": _mean([r.get("tavily_credits", 0) for r in records]),
        },
        "estimated_usd": {
            "total": sum(r.get("estimated_usd", 0) for r in records),
            "mean": _mean([r.get("estimated_usd", 0) for r in records]),
        },
        "searches_mean": _mean([r.get("searches", 0) for r in records]),
        "latency_ms_including_failures": _quantiles(
            [r["processing_ms"] for r in records if r.get("processing_ms") is not None]
        ),
        "gold_discovered_recall_mean": _mean([v for v in discovered if v is not None]),
        "gold_acquired_recall_mean": _mean([v for v in acquired if v is not None]),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in records)),
        "flagged_questions": sum(bool(r.get("flagged_sources")) for r in records),
        "answers_naming_source_ids": sum(
            bool(SOURCE_ID_TEXT.search(r.get("answer") or "")) for r in records
        ),
    }


def attribution(records: list[dict]) -> dict:
    """Split answers that were not correct by how many reference pages the arm acquired."""
    buckets = Counter()
    for record in records:
        if outcome(record) in {"correct", "ungraded"} or not record.get("gold_acquired"):
            continue
        recall = record["gold_acquired"]["recall"]
        if recall is None:
            key = "no_matchable_reference"
        elif recall == 0:
            key = "no_reference_page_acquired"
        elif recall < 1:
            key = "some_reference_pages_acquired"
        else:
            key = "all_reference_pages_acquired"
        buckets[key] += 1
    return dict(sorted(buckets.items()))


def mcnemar_p(b: int, c: int) -> float | None:
    """Exact two-sided McNemar test on discordant pairs."""
    n = b + c
    if n == 0:
        return None
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def required_n(delta: float, discordance: float) -> int | None:
    """Connor (1987) paired-proportion sample size for the observed effect and discordance."""
    if delta == 0 or discordance <= delta**2:
        return None
    root = Z_ALPHA * sqrt(discordance) + Z_BETA * sqrt(discordance - delta**2)
    return int(np.ceil(root**2 / delta**2))


def paired(rows: list[dict], treatment: str, comparison: str) -> dict:
    left, right = [], []
    for row in rows:
        arms = row["arms"]
        if treatment not in arms or comparison not in arms:
            continue
        a, b = outcome(arms[treatment]), outcome(arms[comparison])
        if "ungraded" in (a, b):
            continue
        left.append(int(a == "correct"))
        right.append(int(b == "correct"))
    n = len(left)
    if not n:
        return {"n": 0}
    x, y = np.asarray(left), np.asarray(right)
    differences = x - y
    indices = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    means = differences[indices].mean(axis=1)
    only_treatment = int(((x == 1) & (y == 0)).sum())
    only_comparison = int(((x == 0) & (y == 1)).sum())
    delta = float(differences.mean())
    discordance = (only_treatment + only_comparison) / n
    return {
        "n": n,
        "delta": delta,
        "ci95": np.quantile(means, (0.025, 0.975)).tolist(),
        "only_treatment_correct": only_treatment,
        "only_comparison_correct": only_comparison,
        "discordance": discordance,
        "mcnemar_exact_p": mcnemar_p(only_treatment, only_comparison),
        "n_for_80pct_power_at_observed_effect": required_n(delta, discordance),
    }


def summarize(rows: list[dict], plan: dict | None = None) -> dict:
    arms = (
        plan["arms"] if plan else [arm for arm in ARMS if any(arm in row["arms"] for row in rows)]
    )
    planned = len(plan["question_ids"]) if plan else None
    if plan:
        ids = set(plan["question_ids"])
        observed = [row["question_id"] for row in rows]
        if len(set(observed)) != len(observed) or any(
            row["question_id"] not in ids or not set(row["arms"]) <= set(arms) for row in rows
        ):
            raise ValueError("Stored FRAMES runs do not match the evaluation plan")
    summaries = {
        arm: arm_summary([row["arms"][arm] for row in rows if arm in row["arms"]], planned)
        for arm in arms
    }
    types = sorted({kind for row in rows for kind in row["reasoning_types"]})
    by_type = {}
    for kind in types:
        subset = [row for row in rows if kind in row["reasoning_types"]]
        by_type[kind] = {
            arm: (
                None
                if plan and summaries[arm]["correct_rate"] is None
                else arm_summary(
                    [row["arms"][arm] for row in subset if arm in row["arms"]],
                    len(subset) if plan else None,
                )["correct_rate"]
            )
            for arm in arms
        } | {"n": len(subset)}
    return {
        "questions": len(rows) if planned is None else planned,
        "planned_arm_runs": sum(arm["planned"] for arm in summaries.values()),
        "completed_arm_runs": sum(arm["completed"] for arm in summaries.values()),
        "missing_arm_runs": sum(arm["missing"] for arm in summaries.values()),
        "arm_labels": {arm: ARM_LABELS[arm] for arm in arms},
        "arms": summaries,
        "not_correct_by_reference_pages_acquired": {
            arm: attribution([row["arms"][arm] for row in rows if arm in row["arms"]])
            for arm in arms
            if arm != "A0"
        },
        "correct_rate_by_reasoning_type": by_type,
        "paired": {
            f"{treatment}-{comparison}": {"compares": label} | paired(rows, treatment, comparison)
            for treatment, comparison, label in CONTRASTS
            if treatment in arms and comparison in arms
        },
        "judge_models": sorted({row["judge_model"] for row in rows if row.get("judge_model")}),
        "grader_templates": {
            arm["grader_template"]: arm["grader_sha256"]
            for row in rows
            for arm in row["arms"].values()
            if "grader_template" in arm
        },
    }


def report(
    stage: str,
    root: Path = ROOT,
    mlflow_uri: str = "",
    *,
    evaluation: str | None = None,
    report_commit: str | None = None,
) -> dict:
    if evaluation is None:
        rows = [json.loads(path.read_bytes()) for path in result_paths(root / stage)]
        if not rows:
            raise ValueError("No FRAMES results to report")
        return summarize(rows) | {"stage": stage}
    if report_commit is None:
        report_commit = current_commit()
    directory = evaluation_directory(root, stage, evaluation)
    record = read_evaluation(directory)
    if record is None:
        raise ValueError("No such evaluation")
    rows = [json.loads(path.read_bytes()) for path in result_paths(directory)]
    validate_stored_grades(rows, record.get("judge_identity"))
    summary = (
        summarize(rows, record["plan"])
        | record
        | {
            "stage": stage,
            "evaluation": evaluation,
            "report_commit": report_commit,
        }
    )
    path = directory / "report.json"
    private_json(path, summary)
    if mlflow_uri:
        from groundmark.eval.mlflow_log import log_metrics_artifact

        metrics = {
            key: summary[key]
            for key in ("questions", "planned_arm_runs", "completed_arm_runs", "missing_arm_runs")
        }
        for arm, result in summary["arms"].items():
            for key in ("correct_rate", "accuracy_when_attempted", "searches_mean"):
                if result[key] is not None:
                    metrics[f"{arm}.{key}"] = result[key]
            metrics[f"{arm}.tavily_credits"] = result["tavily_credits"]["total"]
            metrics[f"{arm}.estimated_usd"] = result["estimated_usd"]["total"]
            for quantile, value in result["latency_ms_including_failures"].items():
                if value is not None:
                    metrics[f"{arm}.latency_{quantile}_ms"] = value
        for name, result in summary["paired"].items():
            if result.get("n"):
                metrics[f"{name}.delta"] = result["delta"]
                metrics[f"{name}.discordance"] = result["discordance"]
        params = {
            f"grader.{key}.sha256": value for key, value in summary["grader_templates"].items()
        } | {
            "judge_models": ",".join(summary["judge_models"]),
            "evaluation": evaluation,
            "evaluation_identity": json.dumps(record["identity"], sort_keys=True),
            "report_commit": report_commit,
        }
        log_metrics_artifact(mlflow_uri, f"groundmark-frames-{stage}", path, params, metrics)
    return summary
