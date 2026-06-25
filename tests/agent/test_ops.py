from psxq.agent.ops import op_aggregate, op_extremum
from psxq.models import Record


def test_aggregate_count(recs):
    out = op_aggregate(recs, mode="count")
    assert out == {"mode": "count", "value": 4}


def test_aggregate_sum_skips_nulls(recs):
    out = op_aggregate(recs, field="financials.payout_amount", mode="sum")
    assert out["mode"] == "sum"
    assert out["value"] == 14.0          # 5.0 + 9.0; d3/d4 have no payout
    assert out["n"] == 2


def test_extremum_argmax_payout(recs):
    out = op_extremum(recs, field="financials.payout_amount", mode="argmax")
    assert out["mode"] == "argmax"
    assert [i["doc_id"] for i in out["items"]] == ["d2"]
    assert out["items"][0]["company_name"] == "Beta Ltd"
    assert out["items"][0]["value"] == 9.0
    assert [r.doc_id for r in out["records"]] == ["d2"]


def test_extremum_argmin_payout(recs):
    out = op_extremum(recs, field="financials.payout_amount", mode="argmin")
    assert [i["doc_id"] for i in out["items"]] == ["d1"]   # 5.0 is the min present


def test_extremum_top_k(recs):
    out = op_extremum(recs, field="financials.payout_amount", mode="top_k", k=2)
    assert [i["doc_id"] for i in out["items"]] == ["d2", "d1"]   # 9.0, then 5.0


def test_extremum_tie_breaks_by_doc_id_ascending():
    tied = [
        Record(doc_id="z9", listing_date="2026-06-01", company_name="Z",
               subject="s", financials={"payout_amount": 7.0}),
        Record(doc_id="a1", listing_date="2026-06-01", company_name="A",
               subject="s", financials={"payout_amount": 7.0}),
    ]
    out = op_extremum(tied, field="financials.payout_amount", mode="argmax")
    assert out["items"][0]["doc_id"] == "a1"   # tie -> doc_id ascending


from psxq.agent.ops import op_set_op
from psxq.executor import execute
from psxq.models import QueryPlan, Predicate


def _companies_with(recs, signal):
    plan = QueryPlan(path="structured",
                     filters=[Predicate(field="announcement_signals", op="contains", value=signal)])
    return execute(plan, recs)


def test_set_op_difference_by_company(recs):
    dividends = _companies_with(recs, "Dividend")        # Alpha, Beta
    boards = _companies_with(recs, "Board Meeting")       # Beta, Gamma
    out = op_set_op(dividends, boards, mode="difference", key="company_name")
    assert out == {"mode": "difference", "key": "company_name", "keys": ["Alpha Ltd"]}


def test_set_op_intersection_by_company(recs):
    dividends = _companies_with(recs, "Dividend")
    boards = _companies_with(recs, "Board Meeting")
    out = op_set_op(dividends, boards, mode="intersection", key="company_name")
    assert out["keys"] == ["Beta Ltd"]
