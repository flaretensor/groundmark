import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from random import random
from threading import Lock
from time import sleep
from typing import TypeVar, cast

from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, ValidationError

from groundmark.budget import Amount, BudgetRefused, SpendLedger
from groundmark.config import Credentials, Settings
from groundmark.models import Progress, ResearchError, TokenUsage
from groundmark.pricing import EMBEDDING_MODEL, JUDGE_MODELS, MODEL, PRICES
from groundmark.providers import (
    CompletionRequest,
    Embedder,
    ExtractionClient,
    ExtractionResponse,
    LLMClient,
    ProviderFailure,
    SearchClient,
    SearchResponse,
    SearchResult,
)
from groundmark.telemetry import RunTelemetry

T = TypeVar("T")
Output = TypeVar("Output", bound=BaseModel)

# NVIDIA's model card for Nemotron-3.5-Super-VL recommends temperature 1.0 and top_p 0.95 for
# text, and its request examples allow 16,384 output tokens. The ceiling guards against runaway
# generation and bounds the reserved worst case; it is not a target length.
RECOMMENDED_SAMPLING = {MODEL: (1.0, 0.95)}
GENERATOR_MAX_TOKENS = 16_384
# The judge candidates were compared with an 8,192-token ceiling at temperature 0; keeping both
# means the measured agreement still describes the configured judge.
JUDGE_MAX_TOKENS = 8_192
# Retry schedule of the OpenAI Python SDK, which Nebius's rate-limit guide relies on for busy
# endpoints ("retry with exponential backoff and random jitter"): up to two retries, waits of
# 0.5 s doubling to at most 8 s, each shortened by up to 25% at random, and a server's Retry-After
# honored up to two minutes. Tavily's rate-limit guide likewise says to wait the Retry-After
# value when a response includes one.
MAX_RETRIES = 2
INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0
MAX_RETRY_AFTER = 120.0


def retry_delay(retry_index: int, retry_after: float | None) -> float:
    if retry_after is not None and 0 < retry_after <= MAX_RETRY_AFTER:
        return retry_after
    return min(INITIAL_RETRY_DELAY * 2**retry_index, MAX_RETRY_DELAY) * (1 - 0.25 * random())


@dataclass
class Calls:
    settings: Settings
    credentials: Credentials
    ledger: SpendLedger
    run_id: str
    limit: Amount
    telemetry: RunTelemetry
    llm: LLMClient
    search_client: SearchClient
    embedder: Embedder | None = None
    progress: Callable[[Progress], None] | None = None
    errors: list[ResearchError] = field(default_factory=list)
    tavily_receipts: list[dict] = field(default_factory=list)
    tokens: TokenUsage = field(default_factory=TokenUsage)
    spent: Amount = field(default_factory=Amount)
    credits_stopped: bool = False
    usd_stopped: bool = False
    lock: Lock = field(default_factory=Lock)
    retry_statuses: frozenset[int] | None = None

    @property
    def budget_stopped(self) -> bool:
        return self.credits_stopped or self.usd_stopped

    def error(self, stage: str, error: BudgetRefused | ProviderFailure, retried: bool = False):
        with self.lock:
            if isinstance(error, BudgetRefused):
                if error.kind == "credits":
                    self.credits_stopped = True
                else:
                    self.usd_stopped = True
                entry = ResearchError(kind="budget", stage=stage, budget_kind=error.kind)
            else:
                entry = ResearchError(
                    kind=error.kind,
                    stage=stage,
                    provider=error.provider,
                    http_status=error.status,
                    retried=retried,
                )
            self.errors.append(entry)

    def _add_usage(self, amount: Amount, usage: TokenUsage | None):
        with self.lock:
            self.spent += amount
            if usage is not None:
                self.tokens.input += usage.input
                self.tokens.cached_input += usage.cached_input
                self.tokens.output += usage.output
                self.tokens.reasoning += usage.reasoning

    def _request(
        self,
        operation: str,
        stage: str,
        provider: str,
        worst_case: Amount,
        execute: Callable[[], T],
        usage_of: Callable[[T], tuple[Amount, TokenUsage | None, str | None]],
        model: str | None = None,
    ) -> T:
        delay = 0.0
        for attempt in range(1, MAX_RETRIES + 2):
            with self.telemetry.span(
                f"{provider}.{operation}",
                **{
                    "gen_ai.system": provider,
                    "groundmark.node": stage,
                    "groundmark.run_id": self.run_id,
                    "groundmark.attempt": attempt,
                },
            ) as span:
                if model:
                    span.set_attribute("gen_ai.request.model", model)
                try:
                    if self.usd_stopped or (provider == "tavily" and self.credits_stopped):
                        raise BudgetRefused(kind="usd" if self.usd_stopped else "credits")
                    reservation = self.ledger.reserve(
                        self.run_id, operation, worst_case, self.limit
                    )
                    response = execute()
                    actual, usage, finish = usage_of(response)
                    if actual.exceeds(worst_case):
                        span.set_attribute("groundmark.reservation_underestimated", True)
                    self.ledger.settle(self.run_id, reservation, actual)
                    self._add_usage(actual, usage)
                    if actual.exceeds(worst_case) and self.ledger.scope is not None:
                        self.ledger.scope_blocked = True
                        raise BudgetRefused(
                            "provider usage exceeded evaluation reservation",
                            kind="credits" if actual.credits > worst_case.credits else "usd",
                        )
                    if finish:
                        span.set_attribute("gen_ai.response.finish_reasons", (finish,))
                    if usage is not None:
                        span.set_attributes(
                            {
                                "gen_ai.usage.input_tokens": usage.input,
                                "gen_ai.usage.output_tokens": usage.output,
                                "groundmark.reasoning_tokens": usage.reasoning,
                                "groundmark.cached_tokens": usage.cached_input,
                            }
                        )
                    span.set_attributes(
                        {
                            "groundmark.tavily_credits": actual.credits,
                            "groundmark.estimated_usd": actual.nanos / 1e9,
                        }
                    )
                    return response
                except (ProviderFailure, BudgetRefused) as error:
                    retry = (
                        isinstance(error, ProviderFailure)
                        and error.retryable
                        and (self.retry_statuses is None or error.status in self.retry_statuses)
                        and attempt <= MAX_RETRIES
                        and (error.retry_after is None or error.retry_after <= MAX_RETRY_AFTER)
                    )
                    self.error(stage, error, retried=retry)
                    span.set_status(Status(StatusCode.ERROR))
                    span.set_attribute(
                        "error.type", error.kind if isinstance(error, ProviderFailure) else "budget"
                    )
                    if not retry:
                        raise
                    delay = retry_delay(attempt - 1, error.retry_after)
            sleep(delay)
        raise AssertionError("Unreachable request retry state")

    def structured(
        self,
        stage: str,
        schema: type[Output],
        system: str,
        prompt: str,
        *,
        thinking: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> Output:
        resolved = model or self.settings.model
        judge = resolved in JUDGE_MODELS
        # Judges run in their provider-default mode, where most reason before answering, so they
        # get the reasoning-call timeout.
        reasoning = thinking or judge
        if temperature is None:
            temperature, top_p = RECOMMENDED_SAMPLING.get(resolved, (None, None))
        else:
            top_p = None
        request = CompletionRequest(
            model=resolved,
            system=system,
            prompt=prompt,
            schema=schema,
            thinking=thinking,
            max_tokens=max_tokens or (JUDGE_MAX_TOKENS if judge else GENERATOR_MAX_TOKENS),
            temperature=temperature,
            timeout=(
                self.settings.thinking_on_timeout
                if reasoning
                else self.settings.thinking_off_timeout
            ),
            top_p=top_p,
        )
        price = PRICES[request.model]
        worst_case = Amount(nanos=price.cost(request.estimated_input(), request.max_tokens))

        def usage_of(response):
            usage = response.usage
            actual = (
                Amount(nanos=price.cost(usage.input, usage.output, usage.cached_input))
                if usage is not None
                else worst_case
            )
            return actual, usage, response.finish_reason

        response = self._request(
            "completion",
            stage,
            "nebius",
            worst_case,
            lambda: self.llm.complete(request),
            usage_of,
            request.model,
        )
        if response.finish_reason == "length":
            error = ProviderFailure("nebius", "truncation")
            self.error(stage, error)
            raise error
        try:
            return schema.model_validate_json(self.credentials.redact(response.content))
        except ValidationError:
            error = ProviderFailure("nebius", "invalid_output")
            self.error(stage, error)
            raise error from None

    def _tavily_receipt(self, operation: str, request: dict, response: dict) -> None:
        def redact(value):
            if isinstance(value, str):
                return self.credentials.redact(value)
            if isinstance(value, dict):
                return {redact(key): redact(item) for key, item in value.items()}
            if isinstance(value, list):
                return [redact(item) for item in value]
            return value

        self.tavily_receipts.append(
            redact(
                {
                    "operation": operation,
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "request": request,
                    "response": response,
                }
            )
        )

    def search(self, query: str) -> SearchResponse:
        filters = (
            {"exclude_domains": self.settings.exclude_domains}
            if self.settings.exclude_domains
            else {}
        )
        response = self._request(
            "search",
            "search",
            "tavily",
            Amount(credits=1),
            lambda: self.search_client.search(
                query,
                self.settings.tavily_timeout,
                max_results=self.settings.max_results,
                **filters,
            ),
            lambda response: (
                Amount(credits=1 if response.credits is None else response.credits),
                None,
                None,
            ),
        )

        self._tavily_receipt(
            "search",
            {"query": query, **filters},
            response.raw
            or {
                "results": [
                    asdict(item) if isinstance(item, SearchResult) else item
                    for item in response.results
                ],
                "credits": response.credits,
            },
        )
        return response

    def extract(self, urls: list[str]) -> ExtractionResponse:
        def usage_of(response):
            credits = response.credits
            if credits is None:
                credits = (len(response.pages) + 4) // 5
            return Amount(credits=credits), None, None

        response = self._request(
            "extract",
            "extract",
            "tavily",
            Amount(credits=(len(urls) + 4) // 5),
            lambda: cast(ExtractionClient, self.search_client).extract(
                urls, self.settings.extract_timeout
            ),
            usage_of,
        )

        self._tavily_receipt(
            "extract",
            {"urls": urls, "extract_depth": "basic", "format": "markdown"},
            response.raw
            or {
                "results": response.pages,
                "failed_results": response.failures,
                "credits": response.credits,
            },
        )
        return response

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.embedder is None:
            raise ProviderFailure("nebius", "embedding_unavailable")
        price = PRICES[EMBEDDING_MODEL]
        estimated = 1024 + len(json.dumps(texts, ensure_ascii=False).encode())
        worst_case = Amount(nanos=price.cost(estimated, 0))

        def usage_of(response):
            usage = response.usage
            actual = Amount(nanos=price.cost(usage.input, 0)) if usage else worst_case
            return actual, usage, None

        response = self._request(
            "embedding",
            "extract",
            "nebius",
            worst_case,
            lambda: self.embedder.embed(texts, self.settings.thinking_off_timeout),
            usage_of,
            EMBEDDING_MODEL,
        )
        return response.vectors
