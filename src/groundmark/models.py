from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from groundmark.sources import clean_text

PairVerdict = Literal["supports", "refutes", "not_enough_info"]
ClaimStatus = Literal["supported", "refuted", "not_enough_evidence", "conflicting", "not_checked"]
SentenceStatus = Literal[ClaimStatus, "own_knowledge"]
QuoteMatch = Literal["exact", "normalized", "missing", "not_applicable"]
ExecutionStatus = Literal[
    "ok",
    "provider_error",
    "budget_exhausted",
    "parse_error",
    "evidence_unavailable",
    "invalid_reference",
    "multiple_verdicts",
]
ReferenceIntegrity = Literal["valid", "invalid", "missing"]
EvidenceScope = Literal["snippet", "page"]
ResearchStatus = Literal[
    "budget", "provider_error", "insufficient_evidence", "no_answer", "answered"
]


class ResearchFailure(Exception):
    pass


class StrictOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Action(StrictOutput):
    action: Literal["search", "extract", "finish"]
    query: str
    source_ids: list[str]
    rationale: str


class SearchAction(Action):
    action: Literal["search"]
    query: str = Field(min_length=1)

    @field_validator("query", mode="before")
    @classmethod
    def clean_query(cls, value):
        return clean_text(value).strip() if isinstance(value, str) else value


class ExtractOrFinishAction(Action):
    action: Literal["extract", "finish"]


class ActionRecord(Action):
    status: str
    credits: int
    latency_ms: float
    result_source_ids: list[str]


class Source(BaseModel):
    source_id: str
    url: str
    original_url: str = ""
    canonical_url: str = ""
    title: str
    content: str
    score: float | None = None
    published_date: str | None = None
    retrieved_at: str
    query: str
    round_index: int
    evidence_scope: EvidenceScope = "snippet"
    page_parts: list[str] = Field(default_factory=list)
    page_retrieved_at: str | None = None

    @model_validator(mode="after")
    def read_legacy_urls(self) -> "Source":
        from groundmark.sources import canonical_url

        self.original_url = self.original_url or self.url
        self.canonical_url = self.canonical_url or canonical_url(self.url) or self.url
        return self

    def evidence_text(self, limit: int | None = None) -> str:
        return "\n\n".join((self.content[:limit], *self.page_parts))


class SearchRound(BaseModel):
    round_index: int
    queries: list[str]
    source_ids: list[str]
    cache_hits: int = 0


class Claim(StrictOutput):
    claim_id: str
    text: str
    source_ids: list[str]


class Conflict(StrictOutput):
    topic: str
    description: str
    source_ids: list[str]


class ConflictResult(BaseModel):
    topic: str
    description: str
    source_ids: list[str]
    origin: Literal["verification", "synthesis"] = "verification"


class SynthesisSentence(StrictOutput):
    text: str
    starts_paragraph: bool
    claims: list[Claim]


class Synthesis(StrictOutput):
    sentences: list[SynthesisSentence]
    insufficient_evidence: bool
    missing_information: list[str]
    conflicts: list[Conflict]

    @property
    def claims(self) -> list[Claim]:
        return [claim for sentence in self.sentences for claim in sentence.claims]


class PairJudgment(StrictOutput):
    claim_id: str
    verdict: PairVerdict
    evidence_refs: list[str]
    reason: str


class PairJudgments(StrictOutput):
    pairs: list[PairJudgment]


class PairVerification(BaseModel):
    claim_id: str
    source_id: str
    verdict: PairVerdict
    accepted_verdict: PairVerdict | None
    raw_verdict: PairVerdict | None
    evidence_refs: list[str] = Field(default_factory=list)
    exposed_unit_ids: list[str] = Field(default_factory=list)
    revision_sha256: str | None = None
    reference_integrity: ReferenceIntegrity = "missing"
    execution_status: ExecutionStatus = "ok"
    quote_match: QuoteMatch = "not_applicable"
    evidence_quote: str = ""
    reason: str
    evidence_scope: EvidenceScope = "snippet"
    evidence_preview: str = ""
    cited: bool = True
    error_code: Literal["multiple_verdicts"] | None = None

    @model_validator(mode="before")
    @classmethod
    def read_legacy_pair(cls, data):
        if isinstance(data, dict) and "accepted_verdict" not in data:
            data = dict(data)
            if data.get("error_code") == "multiple_verdicts":
                data.update(accepted_verdict=None, execution_status="multiple_verdicts")
            else:
                data["accepted_verdict"] = data.get("verdict")
        return data

    @field_validator("verdict", "accepted_verdict", "raw_verdict", mode="before")
    @classmethod
    def read_legacy_verdict(cls, value):
        aliases = {
            "supported": "supports",
            "contradicted": "refutes",
            "not_supported": "not_enough_info",
        }
        return aliases.get(value, value) if isinstance(value, str) else value


class ClaimResult(BaseModel):
    claim: Claim
    status: ClaimStatus
    verification_status: Literal["complete", "partial", "incomplete"] = "incomplete"
    pairs: list[PairVerification] = Field(default_factory=list)
    reason: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def read_legacy_status(cls, value):
        aliases = {"contradicted": "refuted", "not_supported": "not_enough_evidence"}
        return aliases.get(value, value) if isinstance(value, str) else value


class TokenUsage(BaseModel):
    input: int = 0
    cached_input: int = 0
    output: int = 0
    reasoning: int = 0


class ResearchError(BaseModel):
    kind: str
    stage: str
    provider: str | None = None
    http_status: int | None = None
    retried: bool = False
    budget_kind: str | None = None


class SpanRecord(BaseModel):
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None = None
    duration_ms: float
    attributes: dict


class ResearchTrace(BaseModel):
    run_id: str
    model: str
    answer_mode: Literal["supported_only", "synthesized"] = "supported_only"
    plan_rationale: str = ""
    rounds: list[SearchRound] = Field(default_factory=list)
    trajectory: list[ActionRecord] = Field(default_factory=list)
    stop_reason: str
    claim_status_counts: dict[str, int] = Field(default_factory=dict)
    pair_verdict_counts: dict[str, int] = Field(default_factory=dict)
    execution_status_counts: dict[str, int] = Field(default_factory=dict)
    reference_integrity_counts: dict[str, int] = Field(default_factory=dict)
    pair_receipts: list[dict] = Field(default_factory=list)
    stripped_source_ids: list[str] = Field(default_factory=list)
    synthesis_source_ids: list[str] = Field(default_factory=list)
    extracted_source_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float
    tokens: TokenUsage
    tavily_credits: int
    estimated_usd: float
    charged_or_reserved_tavily_credits: int
    charged_or_reserved_usd: float
    errors: list[ResearchError] = Field(default_factory=list)
    spans: list[SpanRecord] = Field(default_factory=list)


class Sentence(BaseModel):
    text: str
    starts_paragraph: bool
    claim_ids: list[str]
    status: SentenceStatus


class ResearchResult(BaseModel):
    question: str
    summary: str
    status: ResearchStatus
    insufficient_evidence: bool
    missing_information: list[str]
    claims: list[ClaimResult]
    sentences: list[Sentence] = Field(default_factory=list)
    conflicts: list[ConflictResult]
    sources: list[Source]
    trace: ResearchTrace


class Progress(BaseModel):
    node: str
    round: int
