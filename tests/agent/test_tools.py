from psxq.agent.tools import parse_action, dispatch
from psxq.agent.types import ToolCall


def test_parse_action_strips_fences():
    raw = '```json\n{"tool":"query","args":{"path":"structured","filters":[]}}\n```'
    call = parse_action(raw)
    assert call.tool == "query"
    assert call.args["path"] == "structured"


def test_dispatch_query_runs_executor(recs):
    call = ToolCall(tool="query", args={
        "path": "structured",
        "filters": [{"field": "announcement_signals", "op": "contains", "value": "Dividend"}],
    })
    obs, produced = dispatch(call, results=[], records=recs)
    assert obs["result_id"] == 1
    assert obs["count"] == 2
    assert set(obs["result_doc_ids"]) == {"d1", "d2"}
    assert [r.doc_id for r in produced] == ["d1", "d2"]


def test_dispatch_extremum_references_prior_step(recs):
    q = ToolCall(tool="query", args={
        "path": "structured",
        "filters": [{"field": "announcement_signals", "op": "contains", "value": "Dividend"}]})
    _, prod1 = dispatch(q, results=[], records=recs)
    ex = ToolCall(tool="extremum",
                  args={"source": 1, "field": "financials.payout_amount", "mode": "argmax"})
    obs, produced = dispatch(ex, results=[prod1], records=recs)
    assert obs["items"][0]["company_name"] == "Beta Ltd"
    assert obs["result_doc_ids"] == ["d2"]
    assert [r.doc_id for r in produced] == ["d2"]


def test_dispatch_aggregate_returns_no_records(recs):
    call = ToolCall(tool="aggregate", args={"source": 1, "mode": "count"})
    obs, produced = dispatch(call, results=[recs], records=recs)
    assert obs["value"] == 4
    assert produced is None
