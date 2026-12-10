import json
from functools import partial

import pytest
from conftest import ScriptedLLM, ScriptedSearch, decision, snippet

from groundmark.evidence import PAGE_CHAR_LIMIT, extract_evidence
from groundmark.models import TokenUsage
from groundmark.providers import EmbeddingResponse, ExtractionResponse
from groundmark.research import Options, ResearchRunner


def test_model_selects_extraction_before_writing_and_checking(settings):
    content = "A plant was planned.\n\n" + "x" * 1800 + "\n\nThe plant opened in 2024.\n\n"
    beyond_cap = "Text past the page limit."
    content = content.ljust(200_000, "x") + beyond_cap
    llm = ScriptedLLM(
        Action=[decision(query="plant")],
        ExtractOrFinishAction=[decision("extract", source_ids=["S999", "S1"])],
        Synthesis=[
            {
                "summary": "The plant opened in 2024 [S1].",
                "claims": [
                    {"claim_id": "C1", "text": "The plant opened in 2024.", "source_ids": ["S1"]}
                ],
                "insufficient_evidence": False,
                "missing_information": [],
                "conflicts": [],
            }
        ],
        PairJudgments=[
            {
                "pairs": [
                    {
                        "claim_id": "C1",
                        "verdict": "supports",
                        "reason": "Gives the date.",
                        "evidence_refs": ["U3"],
                    }
                ]
            },
        ],
    )
    search = ScriptedSearch(
        [snippet(content="A plant was planned.")],
        extraction=ExtractionResponse(
            [{"url": "https://example.org/", "raw_content": content}], [], 1
        ),
    )

    class Embedder:
        def embed(self, texts, timeout):
            assert all(beyond_cap not in text for text in texts)
            return EmbeddingResponse(
                [[1, float("2024" in text or text == "When?")] for text in texts],
                TokenUsage(input=70),
            )

    class Reranker:
        def score(self, claim, chunks):
            assert claim in {"When?", "The plant opened in 2024."}
            return [float("2024" in chunk.text) for chunk in chunks]

    result = ResearchRunner(
        settings,
        llm=llm,
        search=search,
        embedder=Embedder(),
        extract_node=partial(extract_evidence, reranker=Reranker()),
    ).run("When?", Options(max_searches=1))
    assert result.claims[0].status == "supported"
    assert result.claims[0].pairs[0].evidence_scope == "page"
    assert result.trace.extracted_source_ids == ["S1"]
    search_step, extract_step = result.trace.trajectory
    assert search_step.action == "search"
    assert extract_step.action == "extract"
    assert extract_step.source_ids == extract_step.result_source_ids == ["S1"]
    assert [request.schema.__name__ for request in llm.requests] == [
        "SearchAction",
        "ExtractOrFinishAction",
        "Synthesis",
        "PairJudgments",
    ]
    assert "The plant opened in 2024." in llm.requests[-2].prompt
    assert result.claims[0].pairs[0].evidence_quote == "The plant opened in 2024."
    assert search.extract_requests == [["https://example.org/"]]
    assert content not in result.model_dump_json()
    (snapshot,) = (settings.cache_dir / "extract" / "revisions").glob("*.json")
    assert json.loads(snapshot.read_text()) == content
    (note,) = [note for note in result.trace.notes if note.startswith("S1: evidence ends")]
    assert note.endswith(f"of {len(content)}; 1 later units omitted")
    assert result.trace.tavily_credits == 2
    date_line = llm.requests[0].prompt.splitlines()[0]
    assert llm.requests[-1].prompt.startswith(f"{date_line}\nQuestion: When?\nClaims:\n")


@pytest.mark.parametrize("oversized", [False, True])
def test_fetch_batches_citations_and_keeps_failures_distinct(settings, oversized):
    urls = ["https://example.org/first", "https://example.org/second"]
    llm = ScriptedLLM(
        Action=[decision(query="plant"), decision("finish")],
        Synthesis=[
            {
                "summary": "The plant opened in 2024.",
                "claims": [
                    {"claim_id": "C1", "text": "Opened in 2024.", "source_ids": ["S1", "S2"]}
                ],
                "insufficient_evidence": False,
                "missing_information": [],
                "conflicts": [],
            }
        ],
        PairJudgments=[
            {
                "pairs": [
                    {
                        "claim_id": "C1",
                        "verdict": "not_enough_info",
                        "evidence_refs": [],
                        "reason": "Page gives no date.",
                    }
                ]
            }
        ],
    )
    pages = [{"url": urls[0], "raw_content": "This version lacks a date."}]
    failures = [{"url": urls[1], "error": "blocked"}]
    if oversized:
        pages.append({"url": urls[1], "raw_content": "x" * (PAGE_CHAR_LIMIT + 1)})
        failures.clear()
    search = ScriptedSearch(
        [snippet(url=urls[0]), snippet(url=urls[1], content="A second source.")],
        extraction=ExtractionResponse(pages, failures, credits=1),
    )
    result = ResearchRunner(settings, llm=llm, search=search).run("When?")
    assert search.extract_requests == [urls]
    assert "This version lacks a date." in llm.requests[-1].prompt
    assert "The plant opened in 2024." not in llm.requests[-1].prompt
    assert result.trace.pair_verdict_counts == {"not_enough_info": 1}
    assert result.trace.execution_status_counts == {"ok": 1, "evidence_unavailable": 1}
    assert result.claims[0].verification_status == "partial"
    assert result.trace.tavily_credits == 2
    if oversized:
        assert result.trace.extracted_source_ids == ["S1"]
        assert (
            f"S2: First evidence unit exceeds the {PAGE_CHAR_LIMIT:,}-character page text limit"
            in result.trace.notes
        )
    assert [pair["accepted_verdict"] for pair in result.trace.pair_receipts] == [
        "not_enough_info",
        None,
    ]


def test_claim_ranked_windows_union_in_document_order(settings, tmp_path):
    from types import SimpleNamespace

    from groundmark.evidence import prepare_verification
    from groundmark.evidence_units import make_revision
    from groundmark.models import Claim, Source

    revision = make_revision(
        "S1", "\n\n".join(f"Passage {i}. " + "word " * 250 for i in range(1, 6)), ""
    )
    source = Source(
        source_id="S1",
        url="https://example.org/",
        title="",
        content="Discovery",
        retrieved_at="",
        query="Where?",
        round_index=1,
    )
    claims = [
        Claim(claim_id=f"C{n}", text=query, source_ids=["S1"])
        for n, query in enumerate(["First claim", "Second claim"], 1)
    ]

    class Reranker:
        def score(self, query, windows):
            preferred = {"First claim": ["U5", "U4", "U2"], "Second claim": ["U4", "U2", "U1"]}[
                query
            ]
            return [
                float(3 - preferred.index(w.unit_ids[0])) if w.unit_ids[0] in preferred else 0.0
                for w in windows
            ]

    context = SimpleNamespace(
        revisions={source.canonical_url: revision},
        calls=SimpleNamespace(embed=lambda texts: [[1.0] for _ in texts]),
        reranker=Reranker(),
    )
    evidence = prepare_verification(claims, [source], context, [])["S1"]
    assert evidence.exposed_unit_ids == ["U1", "U2", "U4", "U5"]
