from psxq.agent.ops import op_aggregate


def test_aggregate_count(recs):
    out = op_aggregate(recs, mode="count")
    assert out == {"mode": "count", "value": 4}


def test_aggregate_sum_skips_nulls(recs):
    out = op_aggregate(recs, field="financials.payout_amount", mode="sum")
    assert out["mode"] == "sum"
    assert out["value"] == 14.0          # 5.0 + 9.0; d3/d4 have no payout
    assert out["n"] == 2
