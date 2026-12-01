import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

from groundmark.evidence_units import render_units_with_offsets
from groundmark.models import Claim, PairJudgment, PairVerification, Source
from groundmark.nli import NLI_LABELS, NLI_MODELS, NLIModel
from groundmark.providers import ProviderFailure
from groundmark.runtime import Calls
from groundmark.verification import (
    VerificationEvidence,
    checked_pair,
    failed_pair,
    unavailable_pairs,
)

_MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _load(model: str, cache: Path) -> NLIModel:
    import torch
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        model,
        revision=NLI_MODELS[model],
        cache_dir=str(cache),
        token=False,
        allow_patterns=[
            "model.safetensors",
            "config.json",
            "tokenizer*",
            "spm.model",
            "*tokens*.json",
        ],
    )
    gpu = os.environ.get("GROUNDMARK_CONTAINER") != "1" and torch.cuda.is_available()
    return NLIModel(
        Path(path), device="cuda" if gpu else "cpu", dtype="float16" if gpu else "float32"
    )


def source_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    # PROVISIONAL: inherited local span scoring width 300 and stride 240, unjustified, debt.
    while start < len(text):
        end = min(start + 300, len(text))
        if text[start:end].strip():
            spans.append((start, end))
        if end == len(text):
            break
        start += 240
    return spans


class LocalNLIVerifier:
    def __init__(self, calls: Calls, scorer: NLIModel | None = None):
        self.calls = calls
        self.scorer = scorer

    def verify(
        self,
        claims: list[Claim],
        sources: list[Source],
        question: str,
        today: str,
        *,
        evidence: dict[str, VerificationEvidence],
    ) -> list[PairVerification]:
        return [
            pair
            for source in sources
            for pair in self.verify_source(claims, source, evidence.get(source.source_id))
        ]

    def verify_source(
        self,
        claims: list[Claim],
        source: Source,
        evidence: VerificationEvidence | None,
    ) -> list[PairVerification]:
        if not claims:
            return []
        if (
            not evidence
            or evidence.failure_status
            or not evidence.revision
            or not evidence.selected()
        ):
            return unavailable_pairs(claims, source, evidence)
        revision = evidence.revision
        if revision.source_id != source.source_id:
            return unavailable_pairs(claims, source, None)
        shown = evidence.selected()
        text, offsets = render_units_with_offsets(shown, revision, include_ids=False)
        spans = source_spans(text)
        passages = [text[a:b] for a, b in spans]
        pairs = []
        try:
            with _MODEL_LOCK:
                scorer = self.scorer or _load(
                    self.calls.settings.resolved_checker_model,
                    Path(os.environ.get("HF_HOME", self.calls.settings.cache_dir / "huggingface"))
                    / "hub",
                )
                probabilities, _ = scorer.score([text] * len(claims), [c.text for c in claims])
                for claim, row in zip(claims, probabilities, strict=True):
                    label = max(range(len(NLI_LABELS)), key=row.__getitem__)
                    refs = []
                    if NLI_LABELS[label] != "not_enough_info" and spans:
                        local, _ = scorer.score(passages, [claim.text] * len(spans))
                        best = max(range(len(local)), key=lambda i: local[i][label])
                        start, end = spans[best]
                        # span/verdict alignment not validated
                        refs = [unit.unit_id for unit, a, b in offsets if a < end and start < b]
                    judgment = PairJudgment(
                        claim_id=claim.claim_id,
                        verdict=NLI_LABELS[label],
                        evidence_refs=refs,
                        reason="Local NLI classification.",
                    )
                    pairs.append(
                        checked_pair(
                            judgment,
                            claim,
                            source,
                            evidence,
                            require_evidence_refs=self.calls.settings.require_evidence_refs,
                        )
                    )
        except (ImportError, LookupError, OSError, RuntimeError, ValueError):
            self.calls.error("verify", ProviderFailure("local-nli", "model_unavailable"))
            return [
                failed_pair(
                    claim, source, evidence, "provider_error", "Local verifier unavailable."
                )
                for claim in claims
            ]
        return pairs
