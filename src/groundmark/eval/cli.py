import argparse
import json
from decimal import Decimal
from functools import partial
from pathlib import Path

from groundmark.eval.datasets import DATASETS
from groundmark.eval.graders import DATASET_GRADERS
from groundmark.eval.splits import freeze
from groundmark.pricing import JUDGE_MODEL, JUDGE_MODELS

STAGES = ("smoke", "dev", "test")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="groundmark-eval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch")
    commands.add_parser("split")
    checker = commands.add_parser("checker")
    checker.add_argument("--mlflow-uri", default="")
    checker.add_argument("--model", action="append")
    analysis = commands.add_parser("checker-analyze")
    analysis.add_argument("receipts", nargs="+", type=Path)
    analysis.add_argument("--output", required=True, type=Path)
    for name in ("fusion-analyze", "cascade-analyze"):
        stored = commands.add_parser(name)
        stored.add_argument("--local-receipts", nargs="+", required=True, type=Path)
        stored.add_argument("--hosted-receipt", required=True, type=Path)
        stored.add_argument("--mlflow-uri", default="")
    hosted = commands.add_parser("checker-hosted")
    hosted.add_argument("--live", action="store_true", required=True)
    hosted.add_argument("--local-receipts", nargs="+", required=True, type=Path)
    hosted.add_argument("--mlflow-uri", default="")
    run = commands.add_parser("run")
    run.add_argument("--stage", choices=STAGES, required=True)
    run.add_argument("--live", action="store_true")
    run.add_argument("--confirm-test", action="store_true")
    judge = commands.add_parser("judge")
    judge.add_argument("--stage", choices=STAGES, required=True)
    judge.add_argument("--confirm-test", action="store_true")
    validate = commands.add_parser("judge-validate")
    validate.add_argument("--dataset", choices=("evouna",), required=True)
    validate.add_argument("--live", action="store_true", required=True)
    validate.add_argument("--stage-cap-usd", type=Decimal, required=True)
    validate.add_argument("--mlflow-uri", default="")
    validate.add_argument("--judge-model", choices=JUDGE_MODELS, default=JUDGE_MODEL)
    validate.add_argument("--probe", type=int, default=0, help="grade only the first N pairs")
    validate.add_argument("--template", choices=DATASET_GRADERS["evouna"])
    validate.add_argument(
        "--retry-unconfirmed",
        action="store_true",
        help="re-grade pairs whose earlier call was interrupted before its outcome was recorded",
    )
    for name in ("frames-run", "frames-judge"):
        frames = commands.add_parser(name)
        frames.add_argument("--stage", choices=STAGES, required=True)
        frames.add_argument("--live", action="store_true", required=True)
        frames.add_argument("--cap-credits", type=int, required=True)
        frames.add_argument("--cap-usd", type=Decimal, required=True)
        frames.add_argument("--confirm-test", action="store_true")
        if name == "frames-run":
            frames.add_argument("--arms", default="A0,A1,A2,A3,A4")
            frames.add_argument("--limit", type=int)
            frames.add_argument("--resume", action="store_true")
        else:
            frames.add_argument(
                "--regrade",
                action="store_true",
                help="grade answers again when existing grades came from another judge model",
            )
    frames_report = commands.add_parser("frames-report")
    frames_report.add_argument("--stage", choices=STAGES, required=True)
    frames_report.add_argument("--mlflow-uri")
    report = commands.add_parser("report")
    report.add_argument("--stage", choices=STAGES, required=True)
    report.add_argument("--mlflow-uri")
    report.add_argument("--latency-markdown", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "fetch":
        for dataset in DATASETS:
            dataset.fetch()
    elif args.command == "split":
        freeze()
    elif args.command == "checker":
        from groundmark.eval.checkers import run_candidates

        failures = run_candidates(args.mlflow_uri, args.model)
        for failure in failures:
            print(json.dumps(failure))
        if failures:
            raise SystemExit(1)
    elif args.command == "checker-analyze":
        from groundmark.eval.checker_analysis import analyze

        try:
            analyze(args.receipts, args.output)
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")
    elif args.command == "fusion-analyze":
        from groundmark.eval.fusion import run_fusion

        try:
            print(run_fusion(args.local_receipts, args.hosted_receipt, args.mlflow_uri))
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")
    elif args.command == "cascade-analyze":
        from groundmark.eval.cascade import run_cascade

        try:
            print(run_cascade(args.local_receipts, args.hosted_receipt, args.mlflow_uri))
        except (ValueError, OSError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")
    elif args.command == "checker-hosted":
        from groundmark.eval.hosted_checker import run_hosted

        try:
            print(json.dumps(run_hosted(args.local_receipts, args.mlflow_uri)))
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")
    elif args.command.startswith("frames-"):
        try:
            _frames(args)
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")
    else:
        if args.command == "run" and not args.live:
            parser.error("run requires --live")
        if args.command in ("run", "judge") and args.stage == "test" and not args.confirm_test:
            parser.error("TEST requires --confirm-test")
        try:
            _evaluate(args)
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")


def _frames(args) -> None:
    from groundmark.config import Settings
    from groundmark.eval import frames

    settings = Settings()
    if args.command == "frames-report":
        from groundmark.eval.frames_report import report

        uri = args.mlflow_uri if args.mlflow_uri is not None else settings.mlflow_tracking_uri
        print(json.dumps(report(args.stage, mlflow_uri=uri), indent=2))
        return
    if args.stage == "test" and not args.confirm_test:
        raise ValueError("TEST requires --confirm-test")
    if args.cap_credits < 0 or not args.cap_usd.is_finite() or args.cap_usd < 0:
        raise ValueError("Stage caps must be nonnegative")
    from groundmark.budget import usd_amount

    ledger = frames.stage_ledger(
        frames.ROOT, args.stage, usd_amount(args.cap_credits, args.cap_usd)
    )
    if args.command == "frames-judge":
        from groundmark.eval.judge import judge_stage, live_judge

        with live_judge(settings, ledger) as judge:
            graded = judge_stage(frames.ROOT / args.stage, judge, regrade=args.regrade)
        pending = sum(
            1
            for path in (frames.ROOT / args.stage).glob("*.json")
            for arm in json.loads(path.read_bytes())["arms"].values()
            if not arm["abstain"] and arm["grade"] is None
        )
        print(
            json.dumps(
                {
                    "graded_arms": graded,
                    "ungraded_arms": pending,
                    "budget_blocked": ledger.scope_blocked,
                }
            )
        )
        if pending:
            raise SystemExit(1)
        return
    arms = tuple(arm.strip() for arm in args.arms.split(",") if arm.strip())
    questions = frames.frames_questions(args.stage)
    if args.stage == "test" and args.limit is None:
        raise ValueError("TEST requires --limit: the first n questions of the TEST pool")
    if args.limit is not None:
        if not 0 < args.limit <= len(questions):
            raise ValueError(f"--limit must be between 1 and {len(questions)}")
        questions = questions[: args.limit]
    from groundmark.research import ResearchFailure

    try:
        research, closed_book, client = frames.live_arms(settings, ledger)
    except ResearchFailure as error:
        raise ValueError(str(error)) from None
    try:
        completed = frames.run_frames_stage(
            args.stage,
            questions,
            arms,
            research,
            closed_book,
            ledger,
            confirm_test=args.confirm_test,
            resume=args.resume,
        )
    finally:
        client.close()
    print(
        json.dumps(
            {
                "stage": args.stage,
                "arms": arms,
                "completed_arm_runs": completed,
                "questions": len(questions),
                "budget_blocked": ledger.scope_blocked,
            }
        )
    )


def _evaluate(args) -> None:
    from groundmark.config import Settings
    from groundmark.eval.runner import ROOT, live_runner, run_stage, stage_ledger, stage_questions
    from groundmark.research import ResearchFailure

    if args.command == "run":
        questions = stage_questions(args.stage)
        ledger = stage_ledger(ROOT, args.stage)
        settings = Settings()
        if args.stage == "smoke":
            from groundmark.pricing import JUDGE_MODEL, MODEL

            if (
                settings.model != MODEL
                or settings.resolved_checker_model != MODEL
                or settings.checker != "nebius"
                or not settings.require_evidence_refs
                or settings.judge_model != JUDGE_MODEL
            ):
                raise ValueError(
                    "Smoke requires the default hosted models and evidence-reference validation"
                )
        try:
            runner = live_runner(settings, ledger)
        except ResearchFailure as error:
            raise ValueError(str(error)) from None
        if args.stage == "smoke":
            from groundmark.eval.judge import judge_record, live_judge
            from groundmark.eval.report import report

            with live_judge(settings, ledger) as judge:
                completed = run_stage(
                    args.stage,
                    questions,
                    runner,
                    ledger,
                    root=ROOT,
                    grade=partial(judge_record, judge=judge, record_usage=True),
                )
            report(args.stage, root=ROOT, mlflow_uri=settings.mlflow_tracking_uri)
        else:
            completed = run_stage(
                args.stage, questions, runner, ledger, root=ROOT, confirm_test=args.confirm_test
            )
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "completed": completed,
                    "eligible": len(questions),
                    "budget_blocked": ledger.scope_blocked,
                }
            )
        )
    elif args.command == "judge":
        from groundmark.eval.judge import grade_live

        print(json.dumps({"graded_arms": grade_live(args.stage, Settings())}))
    elif args.command == "judge-validate":
        from groundmark.budget import usd_amount
        from groundmark.eval.evouna import run_validation

        if not args.stage_cap_usd.is_finite() or not 0 < args.stage_cap_usd <= Decimal("0.50"):
            raise ValueError("--stage-cap-usd must be positive and at most 0.50")
        if args.probe < 0:
            raise ValueError("--probe must be nonnegative")
        result = run_validation(
            usd_amount(0, args.stage_cap_usd),
            args.mlflow_uri,
            judge_model=args.judge_model,
            probe=args.probe,
            template=args.template,
            retry_unconfirmed=args.retry_unconfirmed,
        )
        print(json.dumps(result))
    elif args.command == "report":
        from groundmark.eval.report import latency_markdown, report

        uri = args.mlflow_uri if args.mlflow_uri is not None else Settings().mlflow_tracking_uri
        summary = report(args.stage, mlflow_uri=uri)
        print(latency_markdown(summary) if args.latency_markdown else json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
