from types import SimpleNamespace

import pytest

from groundmark.models import Plan
from groundmark.pricing import MODEL
from groundmark.providers import CompletionRequest, NebiusClient


@pytest.mark.parametrize("thinking", [False, True])
def test_thinking_and_strict_schema_payload(thinking):
    def create(**payload):
        options = payload["extra_body"]["chat_template_kwargs"]
        assert options["enable_thinking"] == thinking
        assert options.get("medium_effort", False) == thinking
        assert payload["response_format"]["json_schema"]["strict"] is True
        assert payload["max_completion_tokens"] == (8192 if thinking else 1024)
        return SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
        )

    client = NebiusClient("mock-nebius")
    try:
        client.client.chat.completions.create = create
        result = client.complete(
            CompletionRequest(
                MODEL,
                "System",
                "Prompt",
                Plan,
                thinking,
                8192 if thinking else 1024,
                0.1,
                90,
            )
        )
        assert result.finish_reason == "stop"
    finally:
        client.close()


def test_tavily_search_passes_exclusions_only_when_configured():
    from groundmark.providers import TavilySearchClient

    requests = []
    client = TavilySearchClient("mock-tavily")

    def search(query, **kwargs):
        requests.append((query, kwargs))
        return {"results": [], "usage": {"credits": 1}}

    try:
        client.client.search = search
        assert client.search("query", 1).credits == 1
        assert (
            client.search("query", 1, exclude_domains=("huggingface.co", "kaggle.com")).credits == 1
        )
    finally:
        client.close()
    assert "exclude_domains" not in requests[0][1]
    assert requests[1][1]["exclude_domains"] == ["huggingface.co", "kaggle.com"]


def test_tavily_extract_requests_basic_markdown_without_query():
    from groundmark.providers import TavilySearchClient

    requests = []
    client = TavilySearchClient("mock-tavily")

    def extract(urls, **kwargs):
        requests.append((urls, kwargs))
        return {"results": [], "failed_results": [{"url": urls[0]}]}

    try:
        client.client.extract = extract
        assert client.extract(["https://example.org/"], 1).failures == [
            {"url": "https://example.org/"}
        ]
    finally:
        client.close()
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


def test_tavily_search_maps_results_to_provider_neutral_records():
    from groundmark.providers import SearchResult, TavilySearchClient

    requests = []
    client = TavilySearchClient("mock-tavily")
    results = [
        {"url": f"https://example.org/{index}", "title": "T", "content": "C", "score": 0.5}
        for index in range(12)
    ] + [{"title": "no url"}]

    def search(query, **kwargs):
        requests.append(kwargs)
        return {"results": results, "usage": {"credits": 1}}

    try:
        client.client.search = search
        response = client.search("query", 1, max_results=3)
    finally:
        client.close()
    assert requests[0]["max_results"] == 3
    assert response.results == [
        SearchResult(f"https://example.org/{index}", "T", "C", 0.5) for index in range(3)
    ]


def test_search_result_requires_only_url():
    from groundmark.providers import SearchResult

    assert SearchResult.coerce({"url": "https://example.org/"}) == SearchResult(
        "https://example.org/"
    )
    assert SearchResult.coerce({"title": "missing url"}) is None
    legacy = {"url": "https://a.org/", "content": "S", "published_date": "2030-01-01"}
    assert SearchResult.coerce(legacy) == SearchResult(
        "https://a.org/", snippet="S", published_at="2030-01-01"
    )
