import json
import math
import os
from dataclasses import dataclass
from typing import Protocol

import openai
import requests
from pydantic import BaseModel
from tavily import TavilyClient
from tavily.errors import TimeoutError as TavilyTimeout

from groundmark.models import TokenUsage
from groundmark.pricing import EMBEDDING_MODEL, JUDGE_MODELS

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/"


def retry_after_seconds(headers) -> float | None:
    """The server-directed wait in seconds, read as the OpenAI Python SDK reads it."""
    if headers is None:
        return None
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            delay = float(value) / divisor
        except ValueError:
            continue
        return delay if math.isfinite(delay) else None
    return None


class ProviderFailure(Exception):
    def __init__(
        self,
        provider: str,
        kind: str,
        status: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(kind)
        self.provider = provider
        self.kind = kind
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind in {"rate_limit", "overloaded", "timeout"}

    @classmethod
    def http(
        cls, provider: str, status: int, retry_after: float | None = None
    ) -> "ProviderFailure":
        kinds = {
            401: "auth",
            403: "forbidden",
            429: "rate_limit",
            432: "credits",
            433: "paid_balance",
            434: "unsupported_fetch",
            529: "overloaded",
        }
        kind = kinds.get(status, "server" if status >= 500 else "request")
        return cls(provider, kind, status, retry_after)


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    system: str
    prompt: str
    schema: type[BaseModel]
    thinking: bool
    max_tokens: int
    temperature: float | None
    timeout: float
    top_p: float | None = None

    def response_format(self) -> dict:
        return {
            "type": "json_schema",
            "json_schema": {
                "strict": True,
                "name": self.schema.__name__,
                "schema": self.schema.model_json_schema(),
            },
        }

    def estimated_input(self) -> int:
        # UTF-8 byte count plus room for the provider's message and schema templates.
        return 1024 + len(
            json.dumps(
                [self.system, self.prompt, self.response_format()], ensure_ascii=False
            ).encode()
        )


@dataclass(frozen=True)
class Completion:
    content: str
    finish_reason: str
    usage: TokenUsage | None


@dataclass(frozen=True)
class SearchResult:
    """Provider-neutral discovery record.

    Only the URL is required: it is the one field every web search API returns and the
    only one document acquisition needs. Titles, snippets, scores and dates differ across
    providers, so they stay optional and an adapter leaves them empty when absent.
    List order is the provider's ranking.
    """

    url: str
    title: str | None = None
    snippet: str | None = None
    score: float | None = None
    published_at: str | None = None

    @classmethod
    def coerce(cls, item: "SearchResult | dict") -> "SearchResult | None":
        """Accept an adapter record or a legacy/test mapping with Tavily-style keys."""
        if isinstance(item, SearchResult):
            return item
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            return None
        score = item.get("score")

        def text(*keys: str) -> str | None:
            for key in keys:
                value = item.get(key)
                if isinstance(value, str) and value:
                    return value
            return None

        return cls(
            url=item["url"],
            title=text("title"),
            snippet=text("snippet", "content"),
            score=float(score) if isinstance(score, int | float) else None,
            published_at=text("published_at", "published_date"),
        )


@dataclass(frozen=True)
class SearchResponse:
    results: list[SearchResult | dict]
    credits: int | None = None
    raw: dict | None = None
    invalid_results: int = 0


@dataclass(frozen=True)
class ExtractionResponse:
    pages: list[dict]
    failures: list[dict]
    credits: int | None = None
    raw: dict | None = None


@dataclass(frozen=True)
class EmbeddingResponse:
    vectors: list[list[float]]
    usage: TokenUsage | None


class LLMClient(Protocol):
    def complete(self, request: CompletionRequest) -> Completion: ...


class SearchClient(Protocol):
    def search(
        self,
        query: str,
        timeout: float,
        *,
        exclude_domains: tuple[str, ...] = (),
        max_results: int = 10,
    ) -> SearchResponse:
        """Return at most max_results ranked SearchResult records; fewer is valid."""
        ...


class ExtractionClient(Protocol):
    def extract(self, urls: list[str], timeout: float) -> ExtractionResponse: ...


class Embedder(Protocol):
    def embed(self, texts: list[str], timeout: float) -> EmbeddingResponse: ...


class NebiusClient:
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key, base_url=NEBIUS_URL, max_retries=0)

    def complete(self, request: CompletionRequest) -> Completion:
        thinking = {"enable_thinking": request.thinking}
        if request.thinking:
            # Keep reasoning enabled while reserving room for the structured response.
            thinking["medium_effort"] = True
        # Judges run in their provider-default reasoning mode so candidates are compared alike.
        extra = None if request.model in JUDGE_MODELS else {"chat_template_kwargs": thinking}
        # Unset sampling values fall back to the provider's defaults for the model.
        sampling = {
            key: value
            for key, value in (("temperature", request.temperature), ("top_p", request.top_p))
            if value is not None
        }
        try:
            response = self.client.chat.completions.create(
                model=request.model,
                messages=[
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": request.prompt},
                ],
                response_format=request.response_format(),
                max_completion_tokens=request.max_tokens,
                timeout=request.timeout,
                extra_body=extra,
                **sampling,
            )
        except openai.APITimeoutError:
            raise ProviderFailure("nebius", "timeout") from None
        except openai.APIStatusError as error:
            raise ProviderFailure.http(
                "nebius", error.status_code, retry_after_seconds(error.response.headers)
            ) from None
        except openai.APIError:
            raise ProviderFailure("nebius", "connection") from None

        usage = None
        if response.usage is not None:
            details = response.usage
            usage = TokenUsage(
                input=details.prompt_tokens,
                cached_input=getattr(details.prompt_tokens_details, "cached_tokens", None) or 0,
                output=details.completion_tokens,
                reasoning=getattr(details.completion_tokens_details, "reasoning_tokens", None) or 0,
            )
        if not response.choices:
            return Completion("", "empty", usage)
        choice = response.choices[0]
        return Completion(choice.message.content or "", choice.finish_reason, usage)

    def embed(self, texts: list[str], timeout: float) -> EmbeddingResponse:
        try:
            response = self.client.embeddings.create(
                model=EMBEDDING_MODEL, input=texts, encoding_format="float", timeout=timeout
            )
        except openai.APITimeoutError:
            raise ProviderFailure("nebius", "timeout") from None
        except openai.APIStatusError as error:
            raise ProviderFailure.http(
                "nebius", error.status_code, retry_after_seconds(error.response.headers)
            ) from None
        except openai.APIError:
            raise ProviderFailure("nebius", "connection") from None
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise ProviderFailure("nebius", "invalid_embeddings")
        return EmbeddingResponse(
            [item.embedding for item in ordered], TokenUsage(input=response.usage.prompt_tokens)
        )

    def close(self) -> None:
        self.client.close()


class TavilySearchClient:
    def __init__(self, api_key: str):
        if os.environ.get("GROUNDMARK_DISABLE_TAVILY") == "1":
            raise RuntimeError("Tavily is disabled for this process")
        self.session = requests.Session()
        self.session.hooks["response"].append(self._check_status)
        self.client = TavilyClient(api_key=api_key, session=self.session)

    @staticmethod
    def _check_status(response, **_):
        if response.status_code >= 400:
            response.close()
            raise ProviderFailure.http(
                "tavily", response.status_code, retry_after_seconds(response.headers)
            )
        operation = (response.url or "").rsplit("/", 1)[-1]
        if response.status_code == 200 and operation in {"search", "extract"}:
            try:
                data = response.json()
            except ValueError:
                raise ProviderFailure("tavily", "invalid_response") from None
            TavilySearchClient._validate_response(data, extraction=operation == "extract")
        return response

    @staticmethod
    def _validate_response(data, *, extraction: bool = False) -> None:
        fields = ("results", "failed_results") if extraction else ("results",)
        if not isinstance(data, dict) or any(not isinstance(data.get(key), list) for key in fields):
            raise ProviderFailure("tavily", "invalid_response")

    @staticmethod
    def _credits(response: dict) -> int | None:
        usage = response.get("usage")
        credits = usage.get("credits") if isinstance(usage, dict) else None
        return credits if type(credits) is int and credits >= 0 else None

    def search(
        self,
        query: str,
        timeout: float,
        *,
        exclude_domains: tuple[str, ...] = (),
        max_results: int = 10,
    ) -> SearchResponse:
        filters = {"exclude_domains": list(exclude_domains)} if exclude_domains else {}
        try:
            data = self.client.search(
                query,
                search_depth="basic",
                max_results=max_results,
                chunks_per_source=3,
                include_usage=True,
                include_published_date=True,
                auto_parameters=False,
                timeout=timeout,
                **filters,
            )
        except (TavilyTimeout, requests.Timeout):
            raise ProviderFailure("tavily", "timeout") from None
        except requests.RequestException:
            raise ProviderFailure("tavily", "connection") from None
        self._validate_response(data)
        results = [
            result for item in data["results"] if (result := SearchResult.coerce(item)) is not None
        ]
        return SearchResponse(
            results[:max_results],
            self._credits(data),
            raw=data,
            invalid_results=len(data["results"]) - len(results),
        )

    def extract(self, urls: list[str], timeout: float) -> ExtractionResponse:
        try:
            data = self.client.extract(
                urls, extract_depth="basic", include_usage=True, format="markdown", timeout=timeout
            )
        except (TavilyTimeout, requests.Timeout):
            raise ProviderFailure("tavily", "timeout") from None
        except requests.RequestException:
            raise ProviderFailure("tavily", "connection") from None
        self._validate_response(data, extraction=True)
        return ExtractionResponse(
            data["results"], data["failed_results"], self._credits(data), raw=data
        )

    def close(self) -> None:
        self.session.close()
