from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, sqrt
from time import perf_counter_ns
from typing import TYPE_CHECKING, Protocol

from groundmark.budget import BudgetRefused
from groundmark.evidence_units import (
    PAGE_CHAR_LIMIT,
    RAW_CHAR_LIMIT,
    FetchFailure,
    SourceRevision,
    UnitWindow,
    unit_windows,
)
from groundmark.models import Claim, PairVerification, Source
from groundmark.providers import ProviderFailure
from groundmark.sources import canonical_url
from groundmark.verification import VerificationEvidence

if TYPE_CHECKING:
    from groundmark.graph import GraphContext, State


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
EMBEDDING_BATCH_SIZE = 32
CROSS_ENCODER_BATCH_SIZE = 16
CANDIDATE_WINDOWS = 20
SELECTED_WINDOWS = 3


class Reranker(Protocol):
    def score(self, query: str, windows: list[UnitWindow]) -> list[float]: ...


def cosine(left: list[float], right: list[float]) -> float:
    scale = sqrt(fsum(x * x for x in left) * fsum(y * y for y in right))
    return fsum(x * y for x, y in zip(left, right, strict=True)) / scale if scale else 0.0


@lru_cache(maxsize=1)
def load_cross_encoder():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, revision=RERANKER_REVISION, device="cpu")


class CrossEncoderReranker:
    def score(self, query: str, windows: list[UnitWindow]) -> list[float]:
        scores = load_cross_encoder().predict(
            [(query, window.text) for window in windows],
            batch_size=CROSS_ENCODER_BATCH_SIZE,
            show_progress_bar=False,
        )
        return list(scores)


def acquire(sources: list[Source], context: GraphContext, notes: list[str]) -> dict[str, str]:
    missing = {
        source.canonical_url: source
        for source in sources
        if source.canonical_url not in context.revisions
    }
    failures = {}
    if not missing:
        return failures
    outcomes = (
        context.page_fetcher.fetch([source.original_url for source in missing.values()])
        if context.page_fetcher is not None
        else []
    )
    for outcome in outcomes:
        url = canonical_url(outcome.url)
        if url not in missing:
            continue
        source = missing[url]
        if isinstance(outcome, FetchFailure):
            failures[source.source_id] = outcome.reason
            continue
        if outcome.completeness_status == "failed":
            failures[source.source_id] = "No usable evidence units"
            continue
        if not outcome.units:
            reason = "No usable evidence units"
            if outcome.completeness_status == "truncated":
                if (outcome.raw_chars or 0) > len(outcome.content) and outcome.dropped_units <= 1:
                    reason = f"First evidence unit runs past the {RAW_CHAR_LIMIT:,}-character raw text limit"
                else:
                    reason = f"First evidence unit exceeds the {PAGE_CHAR_LIMIT:,}-character page text limit"
            failures[source.source_id] = reason
            continue
        revision = outcome.model_copy(update={"source_id": source.source_id})
        context.revisions[url] = revision
        if revision.completeness_status == "truncated":
            notes.append(
                f"{source.source_id}: evidence ends at character {revision.truncated_at_chars} "
                f"of {revision.raw_chars}; {revision.dropped_units} later units omitted"
            )
    for url, source in missing.items():
        if url not in context.revisions:
            reason = failures.setdefault(source.source_id, "Document acquisition unavailable")
            notes.append(f"{source.source_id}: {reason}")
    return failures


def _vectorize(context: GraphContext, texts: list[str]) -> list[list[float]]:
    vectors = []
    for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[offset : offset + EMBEDDING_BATCH_SIZE]
        response = context.calls.embed(batch)
        if len(response) != len(batch) or not response[0]:
            raise ProviderFailure("nebius", "invalid_embeddings")
        vectors.extend(response)
    if any(len(vector) != len(vectors[0]) for vector in vectors):
        raise ProviderFailure("nebius", "invalid_embeddings")
    return vectors


def _rank(
    revision: SourceRevision,
    queries: list[str],
    context: GraphContext,
    *,
    union_in_document_order: bool,
) -> list[UnitWindow]:
    windows = unit_windows(revision.units, revision)
    if not windows or not queries:
        return []
    if len(windows) == 1 or (union_in_document_order and len(windows) <= SELECTED_WINDOWS):
        return windows
    vectors = _vectorize(context, [window.text for window in windows] + queries)
    window_vectors, query_vectors = vectors[: len(windows)], vectors[len(windows) :]
    reranker = context.reranker
    if reranker is None and context.calls.settings.reranker == "cross-encoder":
        reranker = CrossEncoderReranker()
    selected: dict[int, None] = {}
    for query, vector in zip(queries, query_vectors, strict=True):
        order = sorted(range(len(windows)), key=lambda i: -cosine(window_vectors[i], vector))
        candidates = order[:CANDIDATE_WINDOWS]
        if reranker:
            try:
                scores = reranker.score(query, [windows[i] for i in candidates])
                candidates = [
                    i
                    for i, _ in sorted(
                        zip(candidates, scores, strict=True), key=lambda item: -item[1]
                    )
                ]
            except (ImportError, RuntimeError, OSError, TypeError, ValueError):
                error = ProviderFailure("cross-encoder", "model_unavailable")
                context.calls.error("rerank", error)
                raise error from None
        selected.update(dict.fromkeys(candidates[:SELECTED_WINDOWS]))
    return [windows[i] for i in (sorted(selected) if union_in_document_order else selected)]


def prepare_verification(
    claims: list[Claim], sources: list[Source], context: GraphContext, notes: list[str]
) -> dict[str, VerificationEvidence]:
    if not claims:
        return {}
    cited = {source_id for claim in claims for source_id in claim.source_ids}
    failures = acquire([source for source in sources if source.source_id in cited], context, notes)
    queries = list(dict.fromkeys(claim.text for claim in claims))
    evidence = {}
    for source in sources:
        revision = context.revisions.get(source.canonical_url)
        if revision is None:
            evidence[source.source_id] = VerificationEvidence(
                None,
                [],
                "evidence_unavailable",
                failures.get(source.source_id, "No acquired revision for this source"),
            )
            continue
        try:
            selected = _rank(revision, queries, context, union_in_document_order=True)
            ids = [unit_id for window in selected for unit_id in window.unit_ids]
            evidence[source.source_id] = VerificationEvidence(revision, ids)
        except (ProviderFailure, BudgetRefused) as error:
            notes.append(f"{source.source_id}: evidence ranking unavailable ({error.kind})")
            status = "budget_exhausted" if isinstance(error, BudgetRefused) else "provider_error"
            evidence[source.source_id] = VerificationEvidence(revision, [], status, error.kind)
    return evidence


@dataclass
class VerificationRun:
    evidence: dict[str, VerificationEvidence]
    pairs: list[PairVerification]
    selection_ms: float
    verifier_ms: float
    wall_ms: float


def verification_sources(
    read: list[Source], claims: list[Claim], context: GraphContext
) -> list[Source]:
    cited = {source_id for claim in claims for source_id in claim.source_ids}
    return [
        source
        for source in read
        if source.source_id in cited or source.canonical_url in context.revisions
    ]


def check_claims(
    claims: list[Claim],
    sources: list[Source],
    question: str,
    context: GraphContext,
    notes: list[str],
) -> VerificationRun:
    started = perf_counter_ns()
    evidence = prepare_verification(claims, sources, context, notes)
    selected = perf_counter_ns()
    pairs = context.verifier.verify(claims, sources, question, context.today, evidence=evidence)
    finished = perf_counter_ns()
    return VerificationRun(
        evidence,
        pairs,
        (selected - started) / 1e6,
        (finished - selected) / 1e6,
        (finished - started) / 1e6,
    )


def extract_evidence(
    state: State, context: GraphContext, reranker: Reranker | None = None
) -> State:
    wanted = set(state["action"]["source_ids"])
    sources = [Source.model_validate(row) for row in state.get("sources", [])]
    selected = [source for source in sources if source.source_id in wanted]
    notes = list(state.get("notes", []))
    acquire(selected, context, notes)
    if reranker is not None:
        context.reranker = reranker

    received = []
    for source in selected:
        revision = context.revisions.get(source.canonical_url)
        if revision is None:
            continue
        try:
            windows = _rank(revision, [state["question"]], context, union_in_document_order=False)
        except (BudgetRefused, ProviderFailure) as error:
            notes.append(f"{source.source_id}: evidence ranking unavailable ({error.kind})")
            continue
        received.append(source.source_id)
        context.question_parts[source.source_id] = [window.text for window in windows]
        source.page_retrieved_at = revision.retrieved_at
        source.evidence_scope = "page"
    return {
        "sources": [source.model_dump(mode="json") for source in sources],
        "extracted_source_ids": list(
            dict.fromkeys([*state.get("extracted_source_ids", []), *received])
        ),
        "last_extracted_ids": received,
        "notes": notes,
    }
