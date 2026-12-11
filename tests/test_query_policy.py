from conftest import ScriptedLLM, ScriptedSearch, decision, snippet, synthesis

from groundmark.research import ResearchRunner


def plant_synthesis(text="The plant opened in 2024 [S1].", claims=None):
    if claims is None:
        claims = [{"claim_id": "C1", "text": "The plant opened in 2024.", "source_ids": ["S1"]}]
    return synthesis(*claims, text=text)


def test_search_replay_uses_the_requested_result_limit(settings):
    search = ScriptedSearch([], [])
    for limit, hits in ((1, 0), (2, 0), (2, 1)):
        configured = settings.model_copy(update={"max_results": limit, "use_cache": True})
        llm = ScriptedLLM(Action=[decision(query="opening year"), decision("finish")])
        result = ResearchRunner(configured, llm=llm, search=search).run("When did it open?")
        assert result.trace.rounds[0].cache_hits == hits
    assert search.requests == ["opening year", "opening year"]


def test_question_first_query_skips_the_planning_call(settings):
    settings = settings.model_copy(update={"first_query": "question", "max_searches": 1})
    llm = ScriptedLLM(ExtractOrFinishAction=[decision("finish")], Synthesis=[plant_synthesis()])
    search = ScriptedSearch([snippet()])
    result = ResearchRunner(
        settings.model_copy(update={"verify_claims": False}), llm=llm, search=search
    ).run("When did the plant open?")
    assert search.requests == ["When did the plant open?"]
    assert search.options["max_results"] == 10
    assert [request.schema.__name__ for request in llm.requests] == [
        "ExtractOrFinishAction",
        "Synthesis",
    ]
    assert result.trace.trajectory[0].query == "When did the plant open?"


def test_synthesized_answer_without_claim_checks(settings):
    settings = settings.model_copy(update={"answer_mode": "synthesized", "verify_claims": False})
    llm = ScriptedLLM(
        Action=[decision(query="plant opening"), decision("finish")],
        Synthesis=[plant_synthesis()],
    )
    result = ResearchRunner(settings, llm=llm, search=ScriptedSearch([snippet()])).run("When?")
    assert result.summary == "The plant opened in 2024. [S1]"
    assert result.sentences[0].status == "not_checked"
    assert result.claims[0].verification_status == "incomplete"
    assert result.claims[0].pairs == [] and not result.insufficient_evidence
    assert "PairJudgments" not in {request.schema.__name__ for request in llm.requests}


def test_results_cap_and_url_only_results(settings):
    settings = settings.model_copy(update={"max_results": 2, "max_searches": 1})
    results = [
        {"url": "https://a.org/"},
        snippet(url="https://b.org/"),
        snippet(url="https://c.org/", content="Different text."),
    ]
    llm = ScriptedLLM(
        Action=[decision(query="plant")],
        ExtractOrFinishAction=[decision("finish")],
        Synthesis=[plant_synthesis(text="", claims=[])],
    )
    result = ResearchRunner(settings, llm=llm, search=ScriptedSearch(results)).run("When?")
    assert [source.url for source in result.sources] == ["https://a.org/", "https://b.org/"]
    assert result.sources[0].content == "" and result.sources[0].title == "https://a.org/"


def test_oracle_acquires_reference_pages_without_search(settings):
    from groundmark.models import TokenUsage
    from groundmark.providers import EmbeddingResponse, ExtractionResponse

    settings = settings.model_copy(update={"answer_mode": "synthesized", "verify_claims": False})
    page = "# Plant\n\nThe plant opened in 2024.\n"
    urls = ["https://en.wikipedia.org/wiki/Example_Plant", "https://en.wikipedia.org/wiki/Other"]
    search = ScriptedSearch(
        extraction=ExtractionResponse(
            [{"url": url, "raw_content": page} for url in urls], [], credits=1
        )
    )

    class Embedder:
        def embed(self, texts, timeout):
            return EmbeddingResponse([[1.0, 0.0] for _ in texts], TokenUsage(input=5))

    llm = ScriptedLLM(Synthesis=[plant_synthesis()])
    result = ResearchRunner(settings, llm=llm, search=search, embedder=Embedder()).run(
        "When?", oracle_urls=[*urls, urls[0] + "#History", "not a url"]
    )
    assert search.requests == [] and search.extract_requests == [urls]
    assert [request.schema.__name__ for request in llm.requests] == ["Synthesis"]
    assert [step.action for step in result.trace.trajectory] == ["extract"]
    assert result.sources[0].title == "Example Plant"
    assert result.trace.extracted_source_ids == ["S1", "S2"]
    assert "The plant opened in 2024." in llm.requests[0].prompt
    assert result.summary == "The plant opened in 2024. [S1]"
