from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import tracing_context
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from groundmark.analytics import append_result, pair_receipt, provenance
from groundmark.budget import BudgetRefused, SpendLedger, usd_amount
from groundmark.checkpoints import build_checkpointer
from groundmark.config import Credentials, Settings
from groundmark.evidence import extract_evidence
from groundmark.graph import GraphContext, State, build_graph, finalize
from groundmark.local_verifier import LocalNLIVerifier
from groundmark.models import Progress, ResearchFailure, ResearchResult
from groundmark.page_fetcher import PageFetcher
from groundmark.providers import Embedder, LLMClient, NebiusClient, SearchClient, TavilySearchClient
from groundmark.runtime import Calls
from groundmark.sources import clean_text
from groundmark.tavily_pages import TavilyPageFetcher
from groundmark.telemetry import RunTelemetry, mlflow_headers
from groundmark.verification import NebiusVerifier, Verifier

EXAMPLES = (
    "Who won the 2026 Nobel Prize in Physics, and for what?",
    "What is the latest stable release of Python?",
    "What revenue did Apple report for its fiscal 2028 first quarter?",
)


class Options(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    max_searches: Annotated[
        int | None, Field(ge=1, validation_alias=AliasChoices("max_searches", "max_rounds"))
    ] = None
    max_credits: Annotated[int | None, Field(ge=0)] = None
    max_cost: Annotated[float | None, Field(ge=0)] = None
    use_cache: bool | None = None


class ResearchRunner:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        credentials: Credentials | None = None,
        llm: LLMClient | None = None,
        search: SearchClient | None = None,
        embedder: Embedder | None = None,
        verifier_factory: Callable[[Calls], Verifier] | None = None,
        extract_node=extract_evidence,
        page_fetcher: PageFetcher | None = None,
        ledger: SpendLedger | None = None,
    ):
        self.settings = settings or Settings()
        self.credentials = credentials
        self.llm = llm
        self.search = search
        self.embedder = embedder
        self.verifier_factory = verifier_factory or (
            LocalNLIVerifier if self.settings.checker == "local-nli" else NebiusVerifier
        )
        self.extract_node = extract_node
        self.page_fetcher = page_fetcher
        self.ledger = ledger

    def run(
        self,
        question: str,
        options: Options | None = None,
        progress: Callable[[Progress], None] | None = None,
        *,
        eval_question_id: str | None = None,
        eval_arm: str | None = None,
        eval_hook: Callable[[State, GraphContext], dict[str, list[dict]] | None] | None = None,
        oracle_urls: list[str] | None = None,
    ) -> ResearchResult:
        if len(question) > self.settings.max_question_chars or not question.strip():
            raise ResearchFailure("invalid_question")

        settings = self.settings
        options = options or Options()
        live = self.llm is None or self.search is None
        credentials = self.credentials or (Credentials.load() if live else Credentials("", ""))
        question = clean_text(credentials.redact(question.strip())).strip()
        if not question:
            raise ResearchFailure("invalid_question")
        if self.llm is None and not credentials.nebius.get_secret_value():
            raise ResearchFailure("configuration")
        if self.search is None and not credentials.tavily.get_secret_value():
            raise ResearchFailure("configuration")

        credits = settings.max_tavily_credits
        if options.max_credits is not None:
            credits = min(credits, options.max_credits)
        usd = (
            settings.max_usd
            if options.max_cost is None
            else min(settings.max_usd, options.max_cost)
        )
        limit = usd_amount(credits, usd)
        run_id = str(uuid4())
        today = datetime.now(UTC).date().isoformat()
        total_limit = usd_amount(settings.max_total_tavily_credits, settings.max_total_usd)
        ledger = self.ledger or SpendLedger(settings.ledger_path, total_limit)
        nebius = NebiusClient(credentials.nebius.get_secret_value()) if self.llm is None else None
        tavily = (
            TavilySearchClient(credentials.tavily.get_secret_value())
            if self.search is None
            else None
        )
        endpoint = settings.otlp_endpoint
        headers = None
        otlp_note = ""
        if endpoint and settings.mlflow_tracking_uri:
            try:
                headers = mlflow_headers(settings.mlflow_tracking_uri)
            except (httpx.HTTPError, KeyError, ValueError):
                endpoint = ""
                otlp_note = (
                    "The MLflow experiment could not be resolved. The local trace was retained."
                )
        telemetry = RunTelemetry(endpoint, headers)
        calls = Calls(
            settings=settings,
            credentials=credentials,
            ledger=ledger,
            run_id=run_id,
            limit=limit,
            telemetry=telemetry,
            llm=self.llm or nebius,
            search_client=self.search or tavily,
            embedder=self.embedder or nebius,
            progress=progress,
        )
        use_cache = not settings.public_demo and (
            settings.use_cache if options.use_cache is None else options.use_cache
        )
        page_fetcher = None if settings.public_demo else self.page_fetcher
        context = GraphContext(
            calls,
            self.verifier_factory(calls),
            min(options.max_searches or settings.max_searches, settings.max_searches),
            use_cache,
            today=today,
            page_fetcher=page_fetcher or TavilyPageFetcher(calls, use_cache=use_cache),
            oracle_urls=oracle_urls,
        )
        try:
            result, additional_pairs = self._run_graph(question, context, live, eval_hook)
            if otlp_note:
                result.trace.notes.append(otlp_note)
            if settings.public_demo:
                return result
            try:
                metadata = provenance(
                    settings,
                    calls.tavily_receipts,
                    eval_question_id,
                    eval_arm,
                    options.model_dump(mode="json"),
                    list(context.revisions.values()),
                    additional_pairs,
                )
                append_result(settings.artifacts_dir / "runs", result, metadata)
            except OSError:
                result.trace.notes.append("Run analytics could not be written.")
            return result
        finally:
            telemetry.close()
            if nebius is not None:
                nebius.close()
            if tavily is not None:
                tavily.close()

    def _run_graph(
        self,
        question: str,
        context: GraphContext,
        live: bool,
        eval_hook: Callable[[State, GraphContext], dict[str, list[dict]] | None] | None = None,
    ) -> tuple[ResearchResult, dict[str, list[dict]]]:
        additional_pairs = {}
        calls = context.calls
        telemetry = calls.telemetry
        config = {
            "configurable": {"thread_id": calls.run_id},
            "recursion_limit": 2 * self.settings.max_steps + 10,
        }
        checkpointer = (
            nullcontext(InMemorySaver())
            if self.settings.public_demo
            else build_checkpointer(self.settings.checkpoint_url)
        )
        with tracing_context(enabled=False), checkpointer as saver:
            graph = build_graph(saver, self.extract_node)
            with telemetry.span(
                "groundmark.research", **{"groundmark.run_id": calls.run_id}
            ) as root:
                try:
                    if live:
                        calls.ledger.start(calls.run_id)
                except BudgetRefused as error:
                    calls.error("plan", error)
                    result = finalize({"question": question}, context)["result"]
                    persisted = False
                else:
                    result = None
                    for update in graph.stream(
                        {"question": question}, config, context=context, stream_mode="updates"
                    ):
                        if "finalize" in update:
                            result = update["finalize"]["result"]
                    if result is None:
                        raise ResearchFailure("incomplete")
                    persisted = True
                root.set_attribute("groundmark.stop_reason", result["trace"]["stop_reason"])
                for field in ("pair_verdict_counts", "execution_status_counts"):
                    for key, count in result["trace"][field].items():
                        root.set_attribute(f"groundmark.{field}.{key}", count)
                if eval_hook:
                    state = graph.get_state(config).values if persisted else {"question": question}
                    additional_pairs = eval_hook({**state, "result": result}, context) or {}
            elapsed, spans = telemetry.collect()
            result["trace"].update(
                pair_receipts=[
                    pair_receipt(pair)
                    for claim in ResearchResult.model_validate(result).claims
                    for pair in claim.pairs
                ],
                total_latency_ms=elapsed,
                stage_latency_ms=context.stage_latency_ms,
                spans=[span.model_dump(mode="json") for span in spans],
            )
            if persisted:
                graph.update_state(config, {"result": result}, as_node="finalize")
        return ResearchResult.model_validate(result), additional_pairs
