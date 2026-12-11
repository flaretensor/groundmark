from uuid import uuid4

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from groundmark.analytics import append_result, report
from groundmark.mcp_server import build_server
from groundmark.models import ConflictResult


def test_parquet_append_is_idempotent_and_report_has_real_aggregates(tmp_path, outcome):
    assert report(tmp_path)["run_count"] == 0
    first = outcome.model_copy(deep=True)
    first.trace.total_latency_ms = 100
    second = outcome.model_copy(deep=True)
    second.trace.run_id = str(uuid4())
    second.trace.total_latency_ms = 300
    second.trace.tavily_credits = 2
    second.claims[0].status = "not_enough_evidence"
    second.claims[0].pairs[0].execution_status = "evidence_unavailable"
    second.claims[0].pairs[0].accepted_verdict = None
    second.insufficient_evidence = True
    append_result(tmp_path, first)
    append_result(tmp_path, first)
    append_result(tmp_path, second)
    summary = report(tmp_path)
    assert summary["run_count"] == 2
    assert summary["latency_p50_ms"] == 200
    assert summary["latency_p95_ms"] == pytest.approx(290)
    assert summary["tavily_credits"] == 4
    assert summary["quote_verification_rate"] is None
    assert summary["pair_execution_counts"] == [
        {"arm": None, "execution_status": "evidence_unavailable", "count": 1},
        {"arm": None, "execution_status": "ok", "count": 1},
    ]
    assert summary["pair_verdict_counts"] == [
        {"arm": None, "accepted_verdict": "supports", "count": 1},
    ]
    assert summary["claim_statuses"] == [
        {"status": "not_enough_evidence", "count": 1},
        {"status": "supported", "count": 1},
    ]
    assert len(summary["per_run"]) == 2
    assert not list(tmp_path.glob(".pending-*"))


def test_mcp_in_memory_tool_listing_and_invocation(outcome):
    outcome.conflicts = [
        ConflictResult(
            topic="Opening date",
            description="The reported schedule differs from the announcement.",
            source_ids=["S1"],
            origin="synthesis",
        )
    ]
    outcome.missing_information = ["The cost of the plant."]

    class Runner:
        def run(self, question, options):
            assert question == "When?"
            assert options.max_searches == 1
            return outcome

    async def call():
        server = build_server(Runner())
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == ["research"]
            result = await client.call_tool("research", {"question": "When?", "max_searches": 1})
            assert not result.isError
            content = result.structuredContent
            assert content["summary"] == outcome.summary
            assert content["sentences"] == [
                {"text": "The plant opened in 2024.", "status": "supported", "claim_ids": ["C1"]}
            ]
            check = content["claims"][0]["checks"][0]
            assert check["source_id"] == "S1"
            assert (check["verdict"], check["execution_status"]) == ("supports", "ok")
            assert check["evidence"] == "The plant opened in 2024."
            assert content["conflicts"] == [outcome.conflicts[0].model_dump(mode="json")]
            assert content["missing_information"] == outcome.missing_information
            assert content["sources"][0]["url"] == "https://example.org/"
            assert content["cost"]["tavily_credits"] == 2

    anyio.run(call)


def test_eval_grade_records_and_receipts_are_private(settings, outcome):
    import hashlib
    import json
    import stat

    import pyarrow.parquet as pq

    path = settings.artifacts_dir / "runs" / outcome.trace.run_id
    (run,) = pq.read_table(path / "run.parquet").to_pylist()
    (claim,) = pq.read_table(path / "claims.parquet").to_pylist()
    assert run["sentence_statuses"] == ["supported"] and claim["sentence_index"] == 1
    assert run["question"] == "When?"
    assert run["question_id"] is None and run["arm"] is None
    assert len(run["config_sha256"]) == 64
    assert json.loads(run["models"])["agent"] == settings.model
    assert (
        run["sources"][0]["content_sha256"]
        == hashlib.sha256(outcome.sources[0].content.encode()).hexdigest()
    )
    assert json.loads(run["action_trajectory"])[0]["query"] == "plant opening"
    assert claim["claim_text"] == outcome.claims[0].claim.text
    (pair,) = claim["pair_verdicts"]
    assert pair["evidence_refs"] == pair["exposed_unit_ids"] == ["U1"]
    assert pair["accepted_verdict"] == "supports"
    assert pair["revision_sha256"] == run["sources"][0]["revision_sha256"]
    (unit,) = pq.read_table(path / "units.parquet").to_pylist()
    assert unit["revision_sha256"] == pair["revision_sha256"]
    assert unit["unit_id"] == "U1" and unit["start"] == 0
    assert "content" not in unit and "evidence_quote" not in pair
    assert outcome.trace.pair_receipts[0]["evidence_refs"] == ["U1"]
    receipts = json.loads((path / run["raw_tavily_artifact"]).read_bytes())
    assert receipts[0]["operation"] == "search"
    assert receipts[0]["response"]["results"][0]["url"] == outcome.sources[0].url
    assert {stat.S_IMODE(file.stat().st_mode) for file in path.iterdir()} == {0o600}


def test_report_combines_old_quote_and_indexed_pair_receipts(tmp_path, outcome):
    import pyarrow as pa
    import pyarrow.parquet as pq

    append_result(tmp_path, outcome)
    new = tmp_path / outcome.trace.run_id
    old = tmp_path / str(uuid4())
    old.mkdir()
    run = pq.read_table(new / "run.parquet").drop(["sources"])
    pq.write_table(run, old / "run.parquet")
    claim = pq.read_table(new / "claims.parquet").drop(["verification_status", "pair_verdicts"])
    claim = claim.set_column(2, "status", pa.array(["contradicted"]))
    claim = claim.set_column(3, "quote_verified", pa.array([1], type=pa.int32()))
    claim = claim.set_column(4, "quote_attempted", pa.array([1], type=pa.int32()))
    pq.write_table(claim, old / "claims.parquet")
    summary = report(tmp_path)
    assert summary["run_count"] == 2
    assert summary["quote_verification_rate"] == 1
    assert {row["status"] for row in summary["claim_statuses"]} == {"supported", "refuted"}
    assert summary["pair_execution_counts"] == [{"arm": None, "execution_status": "ok", "count": 1}]
