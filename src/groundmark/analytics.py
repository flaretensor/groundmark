import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from groundmark.config import Settings
from groundmark.evidence_units import SourceRevision
from groundmark.models import PairVerification, ResearchResult
from groundmark.nli import NLI_MODELS
from groundmark.pricing import EMBEDDING_MODEL
from groundmark.sources import private_json

PAIR_FIELDS = [
    ("claim_id", pa.string()),
    ("source_id", pa.string()),
    ("revision_sha256", pa.string()),
    ("exposed_unit_ids", pa.list_(pa.string())),
    ("raw_verdict", pa.string()),
    ("evidence_refs", pa.list_(pa.string())),
    ("reference_integrity", pa.string()),
    ("accepted_verdict", pa.string()),
    ("execution_status", pa.string()),
    ("reason", pa.string()),
    ("cited", pa.bool_()),
]
UNIT_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("revision_sha256", pa.string()),
        ("unit_id", pa.string()),
        ("type", pa.string()),
        ("start", pa.int32()),
        ("end", pa.int32()),
        ("table_id", pa.string()),
        ("header_status", pa.string()),
        ("structure_reliability", pa.string()),
    ]
)


def pair_receipt(pair: PairVerification) -> dict:
    return pair.model_dump(mode="json", include={name for name, _ in PAIR_FIELDS})


RUN_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("finished_at", pa.string()),
        ("status", pa.string()),
        ("rounds", pa.int32()),
        ("latency_ms", pa.float64()),
        ("tavily_credits", pa.int32()),
        ("estimated_usd", pa.float64()),
        ("question", pa.string()),
        ("question_id", pa.string()),
        ("arm", pa.string()),
        ("git_commit_sha", pa.string()),
        ("config_sha256", pa.string()),
        ("models", pa.string()),
        (
            "sources",
            pa.list_(
                pa.struct(
                    [
                        ("source_id", pa.string()),
                        ("url", pa.string()),
                        ("original_url", pa.string()),
                        ("canonical_url", pa.string()),
                        ("revision_sha256", pa.string()),
                        ("extraction_method", pa.string()),
                        ("completeness_status", pa.string()),
                        ("truncated_at_chars", pa.int32()),
                        ("content_sha256", pa.string()),
                        ("retrieved_at", pa.string()),
                        ("page_part_sha256s", pa.list_(pa.string())),
                        ("page_retrieved_at", pa.string()),
                    ]
                )
            ),
        ),
        ("action_trajectory", pa.string()),
        ("raw_tavily_artifact", pa.string()),
        ("sentence_statuses", pa.list_(pa.string())),
    ]
)
CLAIM_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("claim_id", pa.string()),
        ("status", pa.string()),
        ("quote_verified", pa.int32()),
        ("quote_attempted", pa.int32()),
        ("claim_text", pa.string()),
        ("verification_status", pa.string()),
        ("pair_verdicts", pa.list_(pa.struct(PAIR_FIELDS))),
        ("sentence_index", pa.int32()),
    ]
)


@dataclass(frozen=True)
class RunProvenance:
    question_id: str | None = None
    arm: str | None = None
    git_commit_sha: str | None = None
    config_sha256: str | None = None
    models: dict = field(default_factory=dict)
    tavily_receipts: list[dict] = field(default_factory=list)
    revisions: list[SourceRevision] = field(default_factory=list)
    additional_arm_pairs: dict[str, list[dict]] = field(default_factory=dict)


def provenance(
    settings: Settings,
    receipts: list[dict],
    question_id: str | None,
    arm: str | None,
    options: dict,
    revisions: list[SourceRevision],
    additional_arm_pairs: dict[str, list[dict]],
) -> RunProvenance:
    commit = settings.git_commit_sha
    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=3
            ).strip()
        except (OSError, subprocess.SubprocessError):
            commit = None
    if commit and not re.fullmatch(r"[0-9a-f]{40}", commit):
        commit = None
    configuration = settings.model_dump(
        mode="json", exclude={"checkpoint_url", "api_url", "otlp_endpoint", "mlflow_tracking_uri"}
    )
    digest = hashlib.sha256(
        json.dumps({"settings": configuration, "options": options}, sort_keys=True).encode()
    ).hexdigest()
    return RunProvenance(
        question_id,
        arm,
        commit,
        digest,
        {
            "agent": settings.model,
            "checker": settings.resolved_checker_model,
            "checker_type": settings.checker,
            "checker_revision": NLI_MODELS.get(settings.resolved_checker_model),
            "embedding": EMBEDDING_MODEL,
            "judge": settings.judge_model,
            "reranker": settings.reranker,
        },
        receipts,
        revisions,
        additional_arm_pairs,
    )


def append_result(
    directory: Path, result: ResearchResult, metadata: RunProvenance | None = None
) -> None:
    metadata = metadata or RunProvenance()
    trace = result.trace
    run_id = str(UUID(trace.run_id))
    destination = directory / run_id
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.is_dir():
        return

    revisions = {revision.source_id: revision for revision in metadata.revisions}
    run = {
        "run_id": run_id,
        "finished_at": datetime.now(UTC).isoformat(),
        "status": result.status,
        "rounds": len(trace.rounds),
        "latency_ms": trace.total_latency_ms,
        "tavily_credits": trace.tavily_credits,
        "estimated_usd": trace.estimated_usd,
        "question": result.question,
        "question_id": metadata.question_id,
        "arm": metadata.arm,
        "git_commit_sha": metadata.git_commit_sha,
        "config_sha256": metadata.config_sha256,
        "models": json.dumps(metadata.models, sort_keys=True),
        "sources": [
            {
                "source_id": source.source_id,
                "url": source.url,
                "original_url": source.original_url,
                "canonical_url": source.canonical_url,
                "revision_sha256": revision.exact_content_sha256 if revision else None,
                "extraction_method": revision.extraction_method if revision else None,
                "completeness_status": revision.completeness_status if revision else None,
                "truncated_at_chars": revision.truncated_at_chars if revision else None,
                "content_sha256": hashlib.sha256(source.content.encode()).hexdigest(),
                "retrieved_at": source.retrieved_at,
                "page_part_sha256s": [
                    hashlib.sha256(part.encode()).hexdigest() for part in source.page_parts
                ],
                "page_retrieved_at": revision.retrieved_at
                if revision
                else source.page_retrieved_at,
            }
            for source in result.sources
            for revision in [revisions.get(source.source_id)]
        ],
        "action_trajectory": json.dumps(
            [step.model_dump(mode="json") for step in trace.trajectory]
        ),
        "raw_tavily_artifact": "raw_tavily.json",
        "sentence_statuses": [sentence.status for sentence in result.sentences],
    }
    sentence_indices = {
        claim_id: index
        for index, sentence in enumerate(result.sentences, 1)
        for claim_id in sentence.claim_ids
    }
    claims = [
        {
            "run_id": run_id,
            "claim_id": row.claim.claim_id,
            "status": row.status,
            "verification_status": row.verification_status,
            "claim_text": row.claim.text,
            "pair_verdicts": [pair_receipt(pair) for pair in row.pairs],
            "sentence_index": sentence_indices.get(row.claim.claim_id),
        }
        for row in result.claims
    ]
    with TemporaryDirectory(prefix=".pending-", dir=directory) as temp:
        staged = Path(temp)
        pq.write_table(pa.Table.from_pylist([run], schema=RUN_SCHEMA), staged / "run.parquet")
        pq.write_table(pa.Table.from_pylist(claims, schema=CLAIM_SCHEMA), staged / "claims.parquet")
        pairs = [
            {"arm": metadata.arm, **pair} for claim in claims for pair in claim["pair_verdicts"]
        ]
        for arm, arm_pairs in metadata.additional_arm_pairs.items():
            pairs.extend({"arm": arm, **pair} for pair in arm_pairs)
        pq.write_table(
            pa.Table.from_pylist(pairs, schema=pa.schema([("arm", pa.string()), *PAIR_FIELDS])),
            staged / "pairs.parquet",
        )
        units = [
            {
                **unit.model_dump(include=set(UNIT_SCHEMA.names)),
                "source_id": revision.source_id,
                "revision_sha256": revision.exact_content_sha256,
            }
            for revision in metadata.revisions
            for unit in revision.units
        ]
        pq.write_table(pa.Table.from_pylist(units, schema=UNIT_SCHEMA), staged / "units.parquet")
        private_json(staged / "raw_tavily.json", metadata.tavily_receipts)
        for path in staged.iterdir():
            path.chmod(0o600)
        try:
            os.rename(staged, destination)
        except OSError:
            if not destination.is_dir():
                raise


def _rows(connection, query: str) -> list[dict]:
    response = connection.execute(query)
    columns = [column[0] for column in response.description]
    return [dict(zip(columns, row, strict=True)) for row in response.fetchall()]


def report(directory: Path) -> dict:
    runs = sorted(directory.glob("*/run.parquet"))
    claims = sorted(directory.glob("*/claims.parquet"))
    pairs = sorted(directory.glob("*/pairs.parquet"))
    if not runs:
        return {"run_count": 0, "run_statuses": [], "claim_statuses": [], "per_run": []}
    with duckdb.connect(":memory:") as connection:
        connection.read_parquet([str(path) for path in runs], union_by_name=True).create_view(
            "runs"
        )
        connection.read_parquet([str(path) for path in claims], union_by_name=True).create_view(
            "claims"
        )
        execution_counts = []
        semantic_counts = []
        if pairs:
            connection.read_parquet([str(path) for path in pairs]).create_view("pairs")
            execution_counts = _rows(
                connection,
                """
                SELECT arm, execution_status, COUNT(*) AS count FROM pairs
                GROUP BY arm, execution_status ORDER BY arm, execution_status
            """,
            )
            semantic_counts = _rows(
                connection,
                """
                SELECT arm, accepted_verdict, COUNT(*) AS count FROM pairs
                WHERE execution_status = 'ok'
                GROUP BY arm, accepted_verdict ORDER BY arm, accepted_verdict
            """,
            )
        headline = _rows(
            connection,
            """
            SELECT COUNT(*) AS run_count,
                   AVG(rounds) AS rounds_mean,
                   quantile_cont(latency_ms, 0.5) AS latency_p50_ms,
                   quantile_cont(latency_ms, 0.95) AS latency_p95_ms,
                   SUM(tavily_credits) AS tavily_credits,
                   SUM(estimated_usd) AS estimated_usd
            FROM runs
            """,
        )[0]
        return {
            **headline,
            "pair_execution_counts": execution_counts,
            "pair_verdict_counts": semantic_counts,
            "run_statuses": _rows(
                connection,
                "SELECT status, COUNT(*) AS count FROM runs GROUP BY status ORDER BY status",
            ),
            "claim_statuses": _rows(
                connection,
                """
                SELECT CASE claims.status
                         WHEN 'contradicted' THEN 'refuted'
                         WHEN 'not_supported' THEN 'not_enough_evidence'
                         ELSE status
                       END AS status, COUNT(*) AS count
                FROM claims GROUP BY 1 ORDER BY 1
                """,
            ),
            "quote_verification_rate": connection.execute(
                "SELECT SUM(quote_verified)::DOUBLE / NULLIF(SUM(quote_attempted), 0) FROM claims"
            ).fetchone()[0],
            "per_run": _rows(
                connection,
                """SELECT run_id, status, rounds, latency_ms, tavily_credits, estimated_usd
                   FROM runs ORDER BY finished_at, run_id""",
            ),
        }
