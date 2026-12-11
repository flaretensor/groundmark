from typing import Annotated, TypedDict

from anyio import to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from groundmark.config import MAX_QUESTION_CHARS
from groundmark.models import (
    ClaimStatus,
    ConflictResult,
    ExecutionStatus,
    PairVerdict,
    ResearchStatus,
    SentenceStatus,
)
from groundmark.research import Options, ResearchFailure, ResearchRunner


class ToolCheck(TypedDict):
    source_id: str
    verdict: PairVerdict
    execution_status: ExecutionStatus
    reason: str
    evidence: str
    evidence_refs: list[str]
    revision_sha256: str | None


class ToolClaim(TypedDict):
    id: str
    text: str
    status: ClaimStatus
    checks: list[ToolCheck]


class ToolSentence(TypedDict):
    text: str
    status: SentenceStatus
    claim_ids: list[str]


class ToolSource(TypedDict):
    id: str
    title: str
    url: str


class ToolCost(TypedDict):
    tavily_credits: int
    estimated_usd: float


class ToolResult(TypedDict):
    summary: str
    status: ResearchStatus
    stop_reason: str
    insufficient_evidence: bool
    missing_information: list[str]
    claims: list[ToolClaim]
    sentences: list[ToolSentence]
    conflicts: list[ConflictResult]
    sources: list[ToolSource]
    cost: ToolCost


def build_server(runner: ResearchRunner | None = None) -> FastMCP:
    server = FastMCP("Groundmark")
    runner = runner or ResearchRunner()

    @server.tool()
    async def research(
        question: Annotated[str, Field(min_length=1, max_length=MAX_QUESTION_CHARS)],
        max_searches: Annotated[int | None, Field(ge=1)] = None,
    ) -> ToolResult:
        "Answer a question from a live web search. The result holds the answer, the status of each sentence, every checked claim with its verdict per source and the evidence, and the run's cost."
        try:
            result = await to_thread.run_sync(
                runner.run, question, Options(max_searches=max_searches)
            )
        except ResearchFailure as error:
            raise ToolError(str(error)) from None
        except Exception:
            raise ToolError("internal") from None
        return {
            "summary": result.summary,
            "status": result.status,
            "stop_reason": result.trace.stop_reason,
            "insufficient_evidence": result.insufficient_evidence,
            "missing_information": result.missing_information,
            "sentences": [
                {"text": sentence.text, "status": sentence.status, "claim_ids": sentence.claim_ids}
                for sentence in result.sentences
            ],
            "claims": [
                {
                    "id": row.claim.claim_id,
                    "text": row.claim.text,
                    "status": row.status,
                    "checks": [
                        {
                            "source_id": pair.source_id,
                            "verdict": pair.verdict,
                            "execution_status": pair.execution_status,
                            "reason": pair.reason,
                            "evidence": pair.evidence_quote,
                            "evidence_refs": pair.evidence_refs,
                            "revision_sha256": pair.revision_sha256,
                        }
                        for pair in row.pairs
                    ],
                }
                for row in result.claims
            ],
            "conflicts": result.conflicts,
            "sources": [
                {"id": source.source_id, "title": source.title, "url": source.url}
                for source in result.sources
            ],
            "cost": {
                "tavily_credits": result.trace.tavily_credits,
                "estimated_usd": result.trace.estimated_usd,
            },
        }

    return server


def main() -> None:
    build_server().run(transport="stdio")
