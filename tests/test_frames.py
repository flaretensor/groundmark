import json

import pytest
from conftest import ScriptedLLM, ScriptedSearch, decision, snippet, synthesis

from groundmark.budget import Amount, BudgetRefused, SpendLedger, usd_amount
from groundmark.config import Credentials
from groundmark.eval.cli import main
from groundmark.eval.frames import (
    PROTOCOL_LIMIT,
    ClosedBook,
    FramesQuestion,
    arm_settings,
    evaluation_identity,
    gold_recall,
    read_evaluation,
    run_frames_stage,
    save_plan,
    stage_ledger,
    wiki_key,
)
from groundmark.eval.frames_report import mcnemar_p, paired, required_n, summarize
from groundmark.eval.judge import AnswerJudge, judge_stage
from groundmark.eval.runner import Question, flags_for
from groundmark.eval.splits import FRAMES_DEV, FRAMES_TEST_POOL, frames_split
from groundmark.evidence import RERANKER_MODEL, RERANKER_REVISION
from groundmark.models import TokenUsage
from groundmark.pricing import LEGACY_JUDGE_MODEL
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


def plant_synthesis(summary):
    claim = {"claim_id": "C1", "text": "The plant opened in 2024.", "source_ids": ["S1"]}
    return synthesis(claim, summary=summary)


class Embedder:
    def embed(self, texts, timeout):
        return EmbeddingResponse([[1.0, 0.0] for _ in texts], TokenUsage(input=5))


def test_flags_require_the_question_and_gold_for_that_source():
    question = Question("frames", "1", "What year?", "2024")
    source = {"source_id": "S1", "url": PLANT, "content": "What year? No date is given."}
    assert flags_for([source], question, [], ("google/frames",)) == []
    receipt = {"response": {"results": [{"url": PLANT, "raw_content": "Year 2024"}]}}
    assert flags_for([source], question, [receipt], ("google/frames",)) == [
        {"source_id": "S1", "flags": ["question_and_gold"]}
    ]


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


def test_stage_and_combined_caps_persist(tmp_path):
    per_run = usd_amount(2000, 15)
    smoke_cap = usd_amount(30, 0.25)
    smoke = stage_ledger(tmp_path, "smoke", "receipt", smoke_cap)
    smoke.reserve("smoke", "extract", usd_amount(29, 0.24), per_run)
    restarted = stage_ledger(tmp_path, "smoke", "receipt", smoke_cap)
    with pytest.raises(BudgetRefused) as last:
        restarted.reserve("smoke-next", "search", Amount(credits=2), per_run)
    assert last.value.kind == "credits"
    assert restarted.scope_blocked

    dev = stage_ledger(tmp_path, "dev", "receipt", usd_amount(140, 0.75))
    dev.reserve("dev", "search", usd_amount(140, 0.75), per_run)
    test = stage_ledger(tmp_path, "test", "receipt", PROTOCOL_LIMIT)
    test.reserve("test", "search", usd_amount(1830, 14), per_run)
    assert test.total() == usd_amount(1999, 14.99)
    with pytest.raises(BudgetRefused) as last:
        dev.reserve("dev", "judge", Amount(nanos=1), per_run)
    assert last.value.kind == "usd"

    combined = stage_ledger(tmp_path, "dev", "other", PROTOCOL_LIMIT)
    combined.reserve("other", "search", Amount(credits=1), per_run)
    with pytest.raises(BudgetRefused) as last:
        combined.reserve("other", "search", Amount(credits=1), per_run)
    assert last.value.kind == "credits"


def test_stage_cap_cannot_exceed_protocol_limit(tmp_path):
    with pytest.raises(ValueError, match="protocol limit"):
        stage_ledger(tmp_path, "dev", "run", usd_amount(PROTOCOL_LIMIT.credits + 1, 1))


def test_cli_requires_caps_and_test_limit_before_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(Credentials, "load", lambda **_: pytest.fail("credentials requested"))
    monkeypatch.setattr("groundmark.eval.frames.ROOT", tmp_path)
    monkeypatch.setattr("groundmark.eval.frames.current_commit", lambda: "x")
    monkeypatch.setattr(
        "groundmark.eval.frames.evaluation_identity", lambda _, commit: {"git_commit": commit}
    )
    monkeypatch.setattr("groundmark.eval.frames.frames_questions", lambda _: [QUESTION])
    with pytest.raises(SystemExit, match="2"):
        main(["frames-run", "--stage", "dev", "--evaluation", "run", "--live"])
    args = [
        "frames-run",
        "--stage",
        "test",
        "--evaluation",
        "run",
        "--live",
        "--cap-credits",
        "1",
        "--cap-usd",
        "0.1",
    ]
    with pytest.raises(SystemExit, match="^1$"):
        main(args)
    assert capsys.readouterr().err.endswith("TEST requires --confirm-test\n")
    with pytest.raises(SystemExit, match="1"):
        main([*args, "--confirm-test"])
    assert (
        capsys.readouterr().err == "TEST requires --limit: the first n questions of the TEST pool\n"
    )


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
    llm = ScriptedLLM(
        **responses, Synthesis=[plant_synthesis(f"The plant opened in 2024 [S1]. {arm}")]
    )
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
    directory = tmp_path / "dev" / "run"
    arms = ("A0", "A1", "A2", "A3", "A4")
    identity = {"git_commit": "recorded"}
    plan = {"stage": "dev", "question_ids": [QUESTION.id], "arms": list(arms)}
    evaluation = save_plan(directory, identity, plan, None, resume=False)
    count = run_frames_stage(directory, [QUESTION], arms, research, closed, ledger)
    assert count == 5
    (path,) = (p for p in directory.glob("*.json") if p.name != "evaluation.json")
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

    assert run_frames_stage(directory, [QUESTION], ("A1",), research, closed, ledger) == 0

    grades = ScriptedLLM(Grade=[{"grade": "B"}] + [{"grade": "A"}] * 4)
    judge = AnswerJudge(settings, Credentials("", ""), ledger, grades)
    judge_commit = "grading"
    assert judge_stage(directory, judge, evaluation=evaluation, judge_commit=judge_commit) == 5
    summary = summarize([json.loads(path.read_bytes())])
    assert summary["arms"]["A0"]["correct_rate"] == 0
    assert summary["arms"]["A3"]["correct_rate"] == 1
    assert summary["paired"]["A1-A0"]["only_treatment_correct"] == 1
    assert summary["correct_rate_by_reasoning_type"]["Temporal reasoning"]["n"] == 1
    assert summary["judge_models"] == [settings.judge_model]
    other = AnswerJudge(
        settings.model_copy(update={"judge_model": LEGACY_JUDGE_MODEL}),
        Credentials("", ""),
        ledger,
        ScriptedLLM(Grade=[{"grade": "A"}] * 5),
    )
    evaluation = read_evaluation(directory)
    with pytest.raises(ValueError, match="--regrade"):
        judge_stage(directory, other, evaluation=evaluation, judge_commit=judge_commit)
    assert (
        judge_stage(
            directory, other, regrade=True, evaluation=evaluation, judge_commit=judge_commit
        )
        == 5
    )
    graded = json.loads(path.read_bytes())
    assert graded["arms"]["A0"]["judge_commit"] == judge_commit
    assert graded["superseded_grades"][0]["arms"]["A0"]["grade"] == "INCORRECT"


def test_evaluations_bind_identity_and_keep_test_plan_frozen(settings, tmp_path):
    directory = tmp_path / "test" / "run"
    directory.parent.mkdir()
    identity = evaluation_identity(settings, "original")
    for arm in ("A1", "A2", "A3", "A4"):
        models = identity["arms"][arm]["models"]
        assert models["reranker"] == RERANKER_MODEL
        assert models["reranker_revision"] == RERANKER_REVISION
    plan = {"stage": "test", "question_ids": [QUESTION.id], "arms": ["A0"]}
    legacy = directory.parent / "legacy.json"
    legacy.touch()
    with pytest.raises(ValueError, match="legacy TEST"):
        save_plan(directory, identity, plan, None, resume=False)
    legacy.unlink()
    record = save_plan(directory, identity, plan, None, resume=False)
    with pytest.raises(ValueError, match="identity does not match"):
        read_evaluation(directory, {"git_commit": "other"})
    with pytest.raises(ValueError, match="requires --resume"):
        save_plan(directory, identity, plan, record, resume=False)
    with pytest.raises(ValueError, match="existing plan"):
        save_plan(directory, identity, plan | {"arms": ["A0", "A1"]}, record, resume=True)
    with pytest.raises(ValueError, match="TEST evaluation"):
        save_plan(directory.with_name("other"), identity, plan, None, resume=False)
    stored = read_evaluation(directory, identity)
    assert save_plan(directory, identity, plan, stored, resume=True) == record


def row(index, left, right):
    grade = {True: "CORRECT", False: "INCORRECT"}
    return {
        "reasoning_types": ["Numerical reasoning"],
        "arms": {
            "A3": {"answer": "response", "grade": grade[left]},
            "A1": {"answer": "response", "grade": grade[right]},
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


def test_report_counts_failed_empty_answers_and_preserves_the_plan_denominator(tmp_path):
    directory = tmp_path / "dev" / "run"
    identity = {"git_commit": "original"}
    first = {"stage": "dev", "question_ids": ["1"], "arms": ["A1"]}
    prior = save_plan(directory, identity, first, None, resume=False)
    plan = first | {"question_ids": ["1", "2", "3"], "arms": ["A1", "A2"]}
    assert save_plan(directory, identity, plan, prior, resume=False)["plan_history"] == [
        first,
        plan,
    ]
    rows = [
        {
            "question_id": "1",
            "reasoning_types": [],
            "arms": {
                "A1": {"answer": "", "stop_reason": "truncation"},
                "A2": {"answer": ""},
            },
        },
        {
            "question_id": "2",
            "reasoning_types": [],
            "arms": {
                "A1": {"answer": "2024", "grade": "CORRECT", "status": "provider_error"},
            },
        },
    ]
    a1 = summarize(rows, plan)["arms"]["A1"]
    assert (a1["planned"], a1["completed"], a1["missing"], a1["correct_rate"]) == (3, 2, 1, None)
    assert a1["counts"]["failed"] == a1["answers_after_failure"] == 1
    legacy = summarize(rows)["arms"]
    assert legacy["A1"]["correct_rate"] == 0.5
    assert legacy["A2"]["counts"]["no_answer"] == 1


def test_report_counts_answers_that_name_source_ids_in_prose():
    from groundmark.eval.frames_report import arm_summary

    records = [
        {"answer": "302,971, though S21 reports 301,286.", "grade": "CORRECT"},
        {"answer": "The Gupta Empire.", "grade": "CORRECT"},
        {"answer": "", "abstain": True},
    ]
    assert arm_summary(records)["answers_naming_source_ids"] == 1
