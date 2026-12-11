from types import SimpleNamespace

import pytest

from groundmark.models import Action
from groundmark.pricing import JUDGE_MODELS, MODEL
from groundmark.providers import CompletionRequest, NebiusClient, SearchResult, TavilySearchClient


@pytest.fixture
def nebius_requests():
    payloads = []
    client = NebiusClient("mock-nebius")

    def create(**payload):
        payloads.append(payload)
        return SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
        )

    client.client.chat.completions.create = create
    try:
        yield client, payloads
    finally:
        client.close()


@pytest.mark.parametrize("thinking", [False, True])
def test_thinking_and_strict_schema_payload(nebius_requests, thinking):
    client, payloads = nebius_requests
    cap = 8192 if thinking else 1024
    result = client.complete(
        CompletionRequest(MODEL, "System", "Prompt", Action, thinking, cap, 0.1, 90)
    )
    (payload,) = payloads
    options = payload["extra_body"]["chat_template_kwargs"]
    assert options["enable_thinking"] == thinking
    assert options.get("medium_effort", False) == thinking
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert payload["max_completion_tokens"] == cap
    assert result.finish_reason == "stop"


@pytest.mark.parametrize("model", JUDGE_MODELS)
def test_judge_models_use_provider_default_reasoning(nebius_requests, model):
    client, payloads = nebius_requests
    client.complete(CompletionRequest(model, "System", "Prompt", Action, False, 1024, 0, 45))
    (payload,) = payloads
    assert payload["model"] == model
    assert payload["extra_body"] is None


@pytest.mark.parametrize(("temperature", "top_p"), [(1.0, 0.95), (0, None), (None, None)])
def test_unset_sampling_values_are_left_to_the_provider(nebius_requests, temperature, top_p):
    client, payloads = nebius_requests
    client.complete(
        CompletionRequest(MODEL, "System", "Prompt", Action, True, 16_384, temperature, 90, top_p)
    )
    (payload,) = payloads
    assert payload.get("temperature") == temperature
    assert payload.get("top_p") == top_p
    assert ("temperature" in payload) == (temperature is not None)
    assert ("top_p" in payload) == (top_p is not None)


@pytest.fixture
def tavily_client():
    client = TavilySearchClient("mock-tavily")
    try:
        yield client
    finally:
        client.close()


def test_tavily_search_passes_exclusions_only_when_configured(tavily_client):

    requests = []

    def search(query, **kwargs):
        requests.append((query, kwargs))
        return {"results": [], "usage": {"credits": 1}}

    tavily_client.client.search = search
    assert tavily_client.search("query", 1).credits == 1
    assert (
        tavily_client.search("query", 1, exclude_domains=("huggingface.co", "kaggle.com")).credits
        == 1
    )
    assert "exclude_domains" not in requests[0][1]
    assert requests[1][1]["exclude_domains"] == ["huggingface.co", "kaggle.com"]


def test_tavily_extract_requests_basic_markdown_without_query(tavily_client):

    requests = []

    def extract(urls, **kwargs):
        requests.append((urls, kwargs))
        return {"results": [], "failed_results": [{"url": urls[0]}]}

    tavily_client.client.extract = extract
    assert tavily_client.extract(["https://example.org/"], 1).failures == [
        {"url": "https://example.org/"}
    ]
    assert requests == [
        (
            ["https://example.org/"],
            {
                "extract_depth": "basic",
                "format": "markdown",
                "include_usage": True,
                "timeout": 1,
            },
        )
    ]


def test_tavily_search_maps_results_to_provider_neutral_records(tavily_client):

    requests = []
    results = [
        {"url": f"https://example.org/{index}", "title": "T", "content": "C", "score": 0.5}
        for index in range(12)
    ] + [{"title": "no url"}]

    def search(query, **kwargs):
        requests.append(kwargs)
        return {"results": results, "usage": {"credits": 1}}

    tavily_client.client.search = search
    response = tavily_client.search("query", 1, max_results=3)
    assert requests[0]["max_results"] == 3
    assert response.results == [
        SearchResult(f"https://example.org/{index}", "T", "C", 0.5) for index in range(3)
    ]


def test_search_result_requires_only_url():
    assert SearchResult.coerce({"url": "https://example.org/"}) == SearchResult(
        "https://example.org/"
    )
    assert SearchResult.coerce({"title": "missing url"}) is None
    legacy = {"url": "https://a.org/", "content": "S", "published_date": "2030-01-01"}
    assert SearchResult.coerce(legacy) == SearchResult(
        "https://a.org/", snippet="S", published_at="2030-01-01"
    )


def test_retry_after_header_is_read_in_seconds():
    from groundmark.providers import retry_after_seconds

    assert retry_after_seconds({"retry-after": "2"}) == 2.0
    assert retry_after_seconds({"retry-after-ms": "1500", "retry-after": "9"}) == 1.5
    assert retry_after_seconds({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}) is None
    assert retry_after_seconds({}) is None and retry_after_seconds(None) is None
