import pytest

from groundmark.budget import Amount, BudgetRefused, SpendLedger, usd_amount
from groundmark.eval.runner import stage_ledger


def test_stage_and_combined_caps_persist(tmp_path):
    smoke = stage_ledger(tmp_path, "smoke")
    per_run = usd_amount(1000, 10)
    smoke.reserve("smoke", "extract", usd_amount(29, 0.24), per_run)
    restarted = stage_ledger(tmp_path, "smoke")
    with pytest.raises(BudgetRefused) as last:
        restarted.reserve("smoke-next", "search", Amount(credits=2), per_run)
    assert last.value.kind == "credits"
    assert restarted.scope_blocked

    dev = stage_ledger(tmp_path, "dev")
    dev.reserve("dev", "search", usd_amount(140, 0.75), per_run)
    test = stage_ledger(tmp_path, "test")
    test.reserve("test", "search", usd_amount(550, 3), per_run)
    assert test.total() == usd_amount(719, 3.99)
    with pytest.raises(BudgetRefused):
        dev.reserve("dev", "judge", usd_amount(0, 0.000001), per_run)

    combined = SpendLedger(smoke.path, usd_amount(720, 4), scope="other", scope_limit=per_run)
    combined.reserve("other", "search", Amount(credits=1), per_run)
    with pytest.raises(BudgetRefused, match="budget"):
        combined.reserve("other", "search", Amount(credits=1), per_run)
