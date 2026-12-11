import json
from datetime import UTC, datetime
from pathlib import Path

from conftest import ScriptedLLM, ScriptedSearch, decision, snippet

from groundmark.models import TokenUsage
from groundmark.providers import Completion
from groundmark.research import Options, ResearchRunner
from groundmark.ui import _VisitorQuestions


def test_public_run_keeps_visitor_content_out_of_storage_and_spans(settings):
    settings = settings.model_copy(update={"public_demo": True, "use_cache": True})
    marker = "visitor-only-marker-45f1957f"
    url = f"https://example.org/{marker}"
    statement = f"The plant opened in 2024. Record {marker}."
    llm = ScriptedLLM(
        Action=[
            Completion(
                json.dumps(decision(query=marker)),
                "stop",
                TokenUsage(input=40, output=8),
            ),
            decision("finish"),
        ],
        Synthesis=[
            {
                "summary": statement + " [S1]",
                "claims": [{"claim_id": "C1", "text": statement, "source_ids": ["S1"]}],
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
                        "evidence_refs": ["U1"],
                        "reason": statement,
                    }
                ],
            }
        ],
    )
    search = ScriptedSearch([snippet(content=statement, url=url)])
    runner = ResearchRunner(settings, llm=llm, search=search)

    result = runner.run(marker, Options(use_cache=True))

    assert result.status == "answered"
    assert result.question == marker
    assert search.requests == [marker]
    assert search.extract_requests == [[url]]
    assert not Path(settings.checkpoint_url).exists()
    assert not settings.cache_dir.exists()
    assert {p for p in settings.artifacts_dir.rglob("*") if p.is_file()} == {settings.ledger_path}
    ledger = settings.ledger_path.read_text()
    assert marker not in ledger
    rows = [json.loads(line) for line in ledger.splitlines()]
    assert rows
    assert {row["scope"] for row in rows} == {None}
    assert result.trace.spans
    assert all(marker not in json.dumps(span.attributes) for span in result.trace.spans)


def test_public_questions_share_a_daily_limit_and_release_early_rejections():
    now = datetime(2026, 12, 12, 23, 59, tzinfo=UTC)
    questions = _VisitorQuestions(lambda: now)
    assert questions.admit(1, internet=True) == (True, now.date())
    assert questions.admit(1, internet=True) == (False, None)
    assert questions.admit(1, internet=False) == (True, None)
    questions.release_rejection(now.date(), "busy")
    assert questions.admit(1, internet=True) == (True, now.date())
    questions.release_rejection(now.date(), "provider_error")
    assert questions.admit(1, internet=True) == (False, None)
    yesterday = now.date()
    now = datetime(2026, 12, 13, tzinfo=UTC)
    assert questions.admit(1, internet=True) == (True, now.date())
    questions.release_rejection(yesterday, "configuration")
    assert questions.admit(1, internet=True) == (False, None)
