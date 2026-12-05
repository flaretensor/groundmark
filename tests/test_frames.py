import json

import pytest
from conftest import ScriptedLLM, ScriptedSearch, decision, snippet

from groundmark.budget import SpendLedger, usd_amount
from groundmark.config import Credentials
from groundmark.eval.cli import main
from groundmark.eval.frames import (
    PROTOCOL_LIMIT,
    ClosedBook,
    FramesQuestion,
    arm_settings,
    gold_recall,
    run_frames_stage,
    stage_ledger,
    wiki_key,
)
from groundmark.eval.frames_report import mcnemar_p, paired, required_n, summarize
from groundmark.eval.judge import AnswerJudge, judge_stage
from groundmark.eval.splits import FRAMES_DEV, FRAMES_TEST_POOL, frames_split
from groundmark.models import TokenUsage
from groundmark.providers import EmbeddingResponse, ExtractionResponse
from groundmark.research import ResearchRunner

PLANT = "https://en.wikipedia.org/wiki/Example_Plant"
QUESTION = FramesQuestion(
    7,
    "In what year did the plant open?",
    "2024",
    ("Temporal reasoning",),
    (PLANT, "https://en.wikipedia.org/w/index.php?search=x&title=Special:Search"),
)


def synthesis(summary):
    return {
        "summary": summary,
        "claims": [{"claim_id": "C1", "text": "The plant opened in 2024.", "source_ids": ["S1"]}],
        "insufficient_evidence": False,
        "missing_information": [],
        "conflicts": [],
    }


class Embedder:
    def embed(self, texts, timeout):
        return EmbeddingResponse([[1.0, 0.0] for _ in texts], TokenUsage(input=5))


def test_wiki_key_normalizes_article_urls():
    assert wiki_key("https://en.wikipedia.org/wiki/Example_plant#History") == "en/Example_plant"
    assert wiki_key("https://en.m.wikipedia.org/wiki/example%20plant") == "en/Example_plant"
    assert wiki_key("https://en.wikipedia.org/w/index.php?title=Bronco&redirect=no") == "en/Bronco"
    assert wiki_key("https://en.wikipedia.org/w/index.php?search=x&title=Special:Search") is None
    assert wiki_key("https://w.wiki/ASFv") is None
    assert wiki_key("https://example.org/wiki/Example_plant") is None
    assert gold_recall(QUESTION, ["https://en.m.wikipedia.org/wiki/Example_Plant"]) == {
        "gold_pages": 1,
        "unmatchable_gold_links": 1,
        "hits": 1,
        "recall": 1.0,
    }


def test_frames_split_is_seeded_disjoint_and_ordered():
    rows = [
        {"": str(i), "reasoning_types": "Numerical reasoning | Tabular reasoning"}
        for i in range(824)
    ]
    first, second = frames_split(rows), frames_split(list(reversed(rows)))
    assert first == second
    assert len(first["dev"]) == FRAMES_DEV and len(first["test"]) == FRAMES_TEST_POOL
    assert len(first["reserve"]) == 824 - FRAMES_DEV - FRAMES_TEST_POOL
    assert not set(first["dev"]) & set(first["test"])
    assert first["smoke"] == first["dev"][:5]
    assert first["reasoning_type_counts"]["dev"]["Tabular reasoning"] == FRAMES_DEV
    with pytest.raises(ValueError, match="Duplicate"):
        frames_split(rows + rows[:1])


def test_stage_cap_cannot_exceed_protocol_limit(tmp_path):
    with pytest.raises(ValueError, match="protocol limit"):
        stage_ledger(tmp_path, "dev", usd_amount(PROTOCOL_LIMIT.credits + 1, 1))


def test_cli_requires_caps_and_test_limit_before_credentials(monkeypatch):
    def forbidden(**_):
        pytest.fail("credentials requested")

    monkeypatch.setattr(Credentials, "load", forbidden)
    with pytest.raises(SystemExit, match="2"):
        main(["frames-run", "--stage", "dev", "--live"])
    with pytest.raises(SystemExit, match="1"):
        main(["frames-run", "--stage", "test", "--live", "--cap-credits", "1", "--cap-usd", "0.1"])


def _runner(settings, ledger, arm, search):
    responses = {
        "A1": {"ExtractOrFinishAction": [decision("finish")]},
        "A2": {
            "Action": [decision(query="plant opening year")],
            "ExtractOrFinishAction": [decision("finish")],
        },
        "A3": {"Action": [decision(query="plant opening"), decision("finish")]},
        "A4": {},
    }[arm]
    llm = ScriptedLLM(**responses, Synthesis=[synthesis(f"The plant opened in 2024 [S1]. {arm}")])
    return ResearchRunner(
        arm_settings(settings, arm),
        llm=llm,
        search=search,
        embedder=Embedder(),
        ledger=ledger,
    )


def test_arms_run_independently_resume_and_grade(settings, tmp_path):
    ledger = SpendLedger(
        tmp_path / "ledger.jsonl",
        PROTOCOL_LIMIT,
        scope="frames-dev",
        scope_limit=usd_amount(100, 1),
    )
    searches = {}

    def research(arm):
        search = ScriptedSearch(
            [snippet(url=PLANT, content="The plant opened in 2024.")],
            extraction=ExtractionResponse(
                [{"url": PLANT, "raw_content": "# Plant\n\nThe plant opened in 2024.\n"}], [], 1
            ),
        )
        searches[arm] = search
        return _runner(settings, ledger, arm, search)

    closed_llm = ScriptedLLM(ClosedBookAnswer=[{"answer": "Perhaps 2019 [S1]"}])
    closed = ClosedBook(settings, Credentials("", ""), ledger, closed_llm)
    root = tmp_path / "eval"
    count = run_frames_stage(
        "dev", [QUESTION], ("A0", "A1", "A2", "A3", "A4"), research, closed, ledger, root=root
    )
    assert count == 5
    (path,) = (root / "dev").glob("*.json")
    row = json.loads(path.read_bytes())
    arms = row["arms"]
    assert arms["A0"]["answer"] == "Perhaps 2019" and arms["A0"]["tavily_credits"] == 0
    assert searches["A1"].requests == [QUESTION.text]
    assert searches["A2"].requests == ["plant opening year"]
    assert searches["A3"].requests == ["plant opening"]
    assert searches["A4"].requests == [] and searches["A4"].extract_requests == [
        list(QUESTION.gold_links)
    ]
    assert arms["A4"]["gold_acquired"]["recall"] == 1.0
    assert arms["A1"]["gold_discovered"]["recall"] == 1.0
    assert arms["A1"]["gold_acquired"]["recall"] == 0.0
    assert arms["A3"]["answer"] == "The plant opened in 2024. A3"
    assert all(searches[arm].options["max_results"] == 10 for arm in ("A1", "A2", "A3"))
    assert all("PairJudgments" not in str(record) for record in arms.values())

    # A second invocation never repeats an arm that already has a record.
    assert run_frames_stage("dev", [QUESTION], ("A1",), research, closed, ledger, root=root) == 0

    grades = ScriptedLLM(Grade=[{"grade": "B"}] + [{"grade": "A"}] * 4)
    judge = AnswerJudge(settings, Credentials("", ""), ledger, grades)
    assert judge_stage(root / "dev", judge) == 5
    summary = summarize([json.loads(path.read_bytes())])
    assert summary["arms"]["A0"]["correct_rate"] == 0
    assert summary["arms"]["A3"]["correct_rate"] == 1
    assert summary["paired"]["A1-A0"]["only_treatment_correct"] == 1
    assert summary["correct_rate_by_reasoning_type"]["Temporal reasoning"]["n"] == 1
    assert summary["judge_models"] == [settings.judge_model]


def test_test_stage_records_plan_and_refuses_reruns(settings, tmp_path):
    ledger = SpendLedger(
        tmp_path / "ledger.jsonl", PROTOCOL_LIMIT, scope="frames-test", scope_limit=usd_amount(9, 1)
    )
    closed = ClosedBook(
        settings, Credentials("", ""), ledger, ScriptedLLM(ClosedBookAnswer=[{"answer": "2024"}])
    )
    root = tmp_path / "eval"
    with pytest.raises(ValueError, match="confirm"):
        run_frames_stage("test", [QUESTION], ("A0",), None, closed, ledger, root=root)
    run_frames_stage(
        "test", [QUESTION], ("A0",), None, closed, ledger, root=root, confirm_test=True
    )
    with pytest.raises(ValueError, match="already started"):
        run_frames_stage(
            "test", [QUESTION], ("A0",), None, closed, ledger, root=root, confirm_test=True
        )
    with pytest.raises(ValueError, match="differs"):
        run_frames_stage(
            "test",
            [QUESTION],
            ("A0", "A1"),
            None,
            closed,
            ledger,
            root=root,
            confirm_test=True,
            resume=True,
        )
    assert (
        run_frames_stage(
            "test",
            [QUESTION],
            ("A0",),
            None,
            closed,
            ledger,
            root=root,
            confirm_test=True,
            resume=True,
        )
        == 0
    )


def row(index, left, right):
    grade = {True: "CORRECT", False: "INCORRECT"}
    return {
        "reasoning_types": ["Numerical reasoning"],
        "arms": {
            "A3": {"abstain": False, "grade": grade[left]},
            "A1": {"abstain": False, "grade": grade[right]},
        },
    }


def test_paired_contrast_statistics():
    rows = [row(i, True, False) for i in range(6)] + [row(i, False, True) for i in range(2)]
    rows += [row(i, True, True) for i in range(12)]
    result = paired(rows, "A3", "A1")
    assert result["n"] == 20 and result["delta"] == pytest.approx(0.2)
    assert result["only_treatment_correct"] == 6 and result["only_comparison_correct"] == 2
    assert result["discordance"] == pytest.approx(0.4)
    assert result["mcnemar_exact_p"] == pytest.approx(2 * (1 + 8 + 28) / 256)
    assert mcnemar_p(0, 0) is None
    assert required_n(0.15, 0.30) == 103
    assert required_n(0.10, 0.25) == 194
    assert required_n(0.0, 0.3) is None


def test_frames_judge_regrades_answers_from_another_judge_model(settings, tmp_path):
    from groundmark.pricing import JUDGE_MODEL, LEGACY_JUDGE_MODEL

    ledger = SpendLedger(
        tmp_path / "ledger.jsonl",
        PROTOCOL_LIMIT,
        scope="frames-smoke",
        scope_limit=usd_amount(0, 1),
    )
    stage = tmp_path / "eval" / "smoke"
    stage.mkdir(parents=True)
    path = stage / "q.json"
    old = {"grade": "CORRECT", "grader_template": "simpleqa_verified", "grader_sha256": "old"}
    row = {
        "dataset": "frames",
        "question": "When did the plant open?",
        "gold": "2024",
        "judge_model": LEGACY_JUDGE_MODEL,
        "arms": {
            "A0": {"answer": "2019", "abstain": False} | old,
            "A1": {"answer": "2024", "abstain": False} | old,
            "A2": {"answer": "", "abstain": True, "grade": None},
        },
    }
    path.write_text(json.dumps(row))
    assert settings.judge_model == JUDGE_MODEL
    llm = ScriptedLLM(Grade=[{"grade": "B"}, {"grade": "A"}])
    judge = AnswerJudge(settings, Credentials("", ""), ledger, llm)
    with pytest.raises(ValueError, match="--regrade"):
        judge_stage(stage, judge)
    assert json.loads(path.read_bytes()) == row

    assert judge_stage(stage, judge, regrade=True) == 2
    graded = json.loads(path.read_bytes())
    assert graded["judge_model"] == JUDGE_MODEL
    assert [graded["arms"][arm]["grade"] for arm in ("A0", "A1", "A2")] == [
        "INCORRECT",
        "CORRECT",
        None,
    ]
    assert graded["arms"]["A0"]["grader_sha256"] != "old"
    (superseded,) = graded["superseded_grades"]
    assert superseded == {"judge_model": LEGACY_JUDGE_MODEL, "arms": {"A0": old, "A1": old}}

    # Grades from the current judge are kept; a repeated regrade makes no calls.
    assert judge_stage(stage, judge, regrade=True) == 0
    assert json.loads(path.read_bytes()) == graded


def test_report_counts_answers_that_name_source_ids_in_prose():
    from groundmark.eval.frames_report import arm_summary

    records = [
        {"answer": "302,971, though S21 reports 301,286.", "grade": "CORRECT"},
        {"answer": "The Gupta Empire.", "grade": "CORRECT"},
        {"answer": "", "abstain": True},
    ]
    assert arm_summary(records)["answers_naming_source_ids"] == 1
