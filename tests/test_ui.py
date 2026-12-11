import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

from groundmark.models import ConflictResult, Progress
from groundmark.research import EXAMPLES

UI = Path("src/groundmark/ui.py").resolve()


def test_screen_renders_claims_sources_and_trace(monkeypatch, outcome):
    outcome.missing_information = ["Costs of $5 and $6 | tax."]
    outcome.sources.append(
        outcome.sources[0].model_copy(update={"source_id": "S2", "title": "Unread source"})
    )
    outcome.conflicts.append(
        ConflictResult(
            topic="Opening date",
            description="S1 and [S2] give different dates.",
            source_ids=["S1"],
            origin="synthesis",
        )
    )
    outcome.conflicts.append(
        ConflictResult(
            topic="Tokyo has 14 million residents.",
            description="Tokyo has 14 million residents.",
            source_ids=["S1"],
            origin="verification",
        )
    )

    class Client:
        def stream(self, question):
            assert question == EXAMPLES[0]
            yield Progress(node="search", round=1)
            yield outcome

    monkeypatch.setattr("groundmark.client.LocalClient", Client)
    app = AppTest.from_file(UI).run()
    assert not app.exception
    assert app.title[0].value == "Groundmark"
    assert [tab.label for tab in app.tabs] == ["Ask", "Search details"]
    app.button(key="example_0").click().run()
    assert not app.exception
    assert app.text_input[0].value == EXAMPLES[0]
    assert not [button for button in app.button if button.key == "example_0"]
    assert [item.value for item in app.subheader] == [
        "Answer",
        "Claims",
        "Conflicts",
        "Sources",
        "Steps",
        "Timing",
        "Usage",
    ]
    answer = app.markdown[0].value
    assert answer.startswith("The plant opened in 2024.\u00a0[1](https://example.org/")
    assert '"Example source")' in answer
    assert not app.info
    assert any(
        row.value == "**Not settled by the sources:**\n\n- Costs of \\$5 and \\$6 \\| tax."
        for row in app.markdown
    )
    labels = [item.label for item in app.expander]
    assert labels[0] == ":blue-badge[Supported] The plant opened in 2024."
    assert labels[1] == '[1](https://example.org/ "Example source") Example source · example.org'
    assert labels[2] == '[2](https://example.org/ "Unread source") Unread source · example.org'
    assert "Full trace (JSON)" not in labels
    captions = [row.value for row in app.caption]
    assert "1 shown to the model · 1 retrieved only" in captions
    assert "Shown to the model · retrieved " in " ".join(captions)
    assert any(row.startswith("Retrieved, not shown to the model") for row in captions)
    assert "Noted by the model while writing the answer, not checked" in captions
    assert "Found by checking claims against the pages" in captions
    assert any(row.value.startswith("Tokyo has 14 million residents. [1](") for row in app.markdown)
    assert any(
        row.value.startswith("**Opening date** · Source 1 and source 2 give different dates. [1](")
        for row in app.markdown
    )
    assert any(row.startswith("1 of 1 claim supported · ") for row in captions)
    assert not any("Tavily" in row or "$" in row for row in captions)
    assert not any("S1" in row.value or "S2" in row.value for row in app.markdown)
    assert any(row.value == "> The plant opened in 2024." for row in app.markdown)
    assert not app.json
    assert any(
        row.value
        == "1 search · 1 page read, 1 to check claims · stopped because the agent chose to finish"
        for row in app.markdown
    )
    steps = [row.value for row in app.markdown if row.value.startswith("**")]
    assert '**1. Search** · "plant opening" · 1 new source' in steps
    assert "**2. Finish**" in steps
    timing = app.dataframe[0].value
    assert list(timing["Stage"])[:2] == ["Decide next step", "Search and read"]
    assert not any(row.value.startswith("Run ") for row in app.caption)


def test_synthesized_answer_flags_contradicted_claims(outcome):
    from groundmark.ui import ANSWER_HELP, CONTRADICTED

    outcome.trace.answer_mode = "synthesized"
    outcome.summary = "The plant opened in 2024 [S1]."
    app = AppTest.from_file(UI)
    app.session_state["result"] = outcome
    app.run()
    assert not app.exception
    assert app.subheader[0].proto.help == ANSWER_HELP["synthesized"]
    assert not app.warning
    outcome.claims[0].status = "refuted"
    app.session_state["result"] = outcome
    app.run()
    assert [item.value for item in app.warning] == [CONTRADICTED]
    assert app.markdown[0].value.startswith("The plant opened in 2024\u00a0[1](")


def test_insufficient_evidence_precedes_zero_supported_claim_summary(outcome):
    outcome.summary = ""
    outcome.claims[0].status = "not_enough_evidence"
    outcome.claims[0].pairs = []
    outcome.insufficient_evidence = True
    outcome.missing_information = ["The opening year."]
    outcome.trace.total_latency_ms = 4200
    app = AppTest.from_file(UI)
    app.session_state["result"] = outcome
    app.run()
    assert not app.exception
    items = [item.value for item in app.tabs[0] if item.type in {"info", "markdown", "caption"}]
    assert (
        items.index("The retrieved sources don't fully answer this question.")
        < items.index("**Not settled by the sources:**\n\n- The opening year.")
        < items.index("0 of 1 claim supported · 4.2 s")
    )


def test_escape_blocks_markdown_structure():
    from groundmark.ui import _escape

    assert _escape("Title\n===\n- item\n+ more!") == "Title\n\\=\\=\\=\n\\- item\n\\+ more\\!"


def test_empty_question_does_not_start(monkeypatch):
    class Client:
        def stream(self, question):
            raise AssertionError("research should not start")

    monkeypatch.setattr("groundmark.client.LocalClient", Client)
    app = AppTest.from_file(UI).run()
    app.button[0].click().run()
    assert [warning.value for warning in app.warning] == ["Enter a question first."]
    assert app.text_input[0].proto.max_chars == 1024
    assert not app.error
    assert not app.exception


def test_sources_are_numbered_in_answer_order(outcome):
    from groundmark.ui import _numbers, _plain

    first = outcome.sources[0]
    outcome.sources = [
        first.model_copy(update={"source_id": "S1"}),
        first.model_copy(update={"source_id": "S2"}),
        first.model_copy(update={"source_id": "S3"}),
        first.model_copy(update={"source_id": "S4"}),
    ]
    outcome.summary = "First. [S3]\n\nSecond. [S2] [S3]"
    outcome.trace.synthesis_source_ids = ["S4", "S3", "S2"]
    numbers = _numbers(outcome)
    assert numbers == {"S3": 1, "S2": 2, "S4": 3, "S1": 4}
    assert _plain("S4 and [S1] differ; S9 and SS2 are unknown. S3 too.", numbers) == (
        "Source 3 and source 4 differ; S9 and SS2 are unknown. Source 1 too."
    )


def test_favicon_ships_with_the_package():
    from groundmark.ui import FAVICON

    assert FAVICON.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_uncounted_verdicts_and_only_retrieval_date_are_shown(outcome):
    pair = outcome.claims[0].pairs[0]
    outcome.claims[0].pairs = [
        pair.model_copy(
            update={
                "verdict": "not_enough_info",
                "accepted_verdict": "not_enough_info",
                "raw_verdict": "supports",
                "execution_status": "invalid_reference",
                "evidence_quote": "",
            }
        ),
        pair.model_copy(
            update={
                "source_id": "S1",
                "execution_status": "evidence_unavailable",
                "reason": "Extract reported a failed result",
                "evidence_quote": "",
            }
        ),
    ]
    outcome.sources[0].published_date = "Thu, 25 Jun 2026 00:00:00 GMT"
    outcome.sources[0].retrieved_at = "2026-11-20T20:48:54.506036+00:00"
    app = AppTest.from_file(UI)
    app.session_state["result"] = outcome
    app.run()
    assert not app.exception
    assert not any(row.value.startswith("> ") for row in app.markdown)
    labels = [row.value for row in app.markdown]
    assert any(row.endswith("**Verdict not counted**") for row in labels)
    assert any(row.endswith("**Not checked**") for row in labels)
    captions = [row.value for row in app.caption]
    assert any(
        "said this source supports the claim but pointed to evidence" in row for row in captions
    )
    assert (
        "No page text was available for this source. Detail\\: Extract reported a failed result"
        in captions
    )
    assert "Shown to the model · retrieved Nov 20, 2026, 20\\:48 UTC · page read" in captions
    assert not any("published" in row for row in captions)
    assert outcome.sources[0].published_date == "Thu, 25 Jun 2026 00:00:00 GMT"


def test_expanders_are_keyed_by_run_so_new_answers_start_collapsed(outcome):
    app = AppTest.from_file(UI)
    app.session_state["result"] = outcome
    app.run()
    assert not app.exception
    run_id = outcome.trace.run_id
    assert [item.key for item in app.expander] == [f"claim_{run_id}_0", f"source_{run_id}_0"]
    assert not any(item.proto.expanded for item in app.expander)
    app.session_state["result"] = outcome.model_copy(
        update={"trace": outcome.trace.model_copy(update={"run_id": "next-run"})}
    )
    app.run()
    assert [item.key for item in app.expander] == ["claim_next-run_0", "source_next-run_0"]


def test_adjacent_citations_are_sorted_and_deduplicated(outcome):
    from groundmark.ui import _cited, _numbers

    first = outcome.sources[0]
    outcome.sources = [first.model_copy(update={"source_id": f"S{n}"}) for n in (1, 2, 3)]
    outcome.summary = "First. [S1] [S2]\n\nSecond. [S3][S1] [S2] [S1] [S9]"
    outcome.trace.synthesis_source_ids = ["S1", "S2", "S3"]
    numbers = _numbers(outcome)
    sources = {source.source_id: source for source in outcome.sources}
    text = _cited(outcome.summary, sources, numbers)
    second = text.split("\n\n")[1]
    assert [int(n) for n in re.findall(r"\[([0-9]+)\]\(", second)] == [1, 2, 3]
    assert second.startswith("Second. [1](")
    assert second.endswith("\\[S9\\]")


def test_steps_count_pages_read_and_explain_actions_that_did_not_run(outcome):
    from groundmark.models import ActionRecord

    search, finish = outcome.trace.trajectory
    outcome.trace.trajectory = [
        search,
        ActionRecord(
            action="extract",
            query="",
            source_ids=["S1"],
            rationale="Read [S1] for the opening date.",
            status="executed",
            credits=1,
            latency_ms=1.0,
            result_source_ids=["S1"],
        ),
        search.model_copy(update={"status": "duplicate", "result_source_ids": []}),
        finish,
    ]
    app = AppTest.from_file(UI)
    app.session_state["result"] = outcome
    app.run()
    assert not app.exception
    assert any(
        row.value == "1 search · 1 page read · stopped because the agent chose to finish"
        for row in app.markdown
    )
    steps = [row.value for row in app.markdown if row.value.startswith("**")]
    assert "**2. Read pages** · source 1 · 1 page" in steps
    assert '**3. Search** · "plant opening"' in steps
    captions = [row.value for row in app.caption]
    assert "Not run: the query repeated an earlier search." in captions
    assert "Read source 1 for the opening date." in captions
