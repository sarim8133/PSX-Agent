import json
import psxq.agent.loop as loop_mod
from psxq.agent.loop import run_agent


def _scripted(actions):
    """Return a fake call_model that yields the next scripted action each call."""
    queue = list(actions)

    def fake_call_model(prompt, client=None, **kw):
        return json.dumps(queue.pop(0))
    return fake_call_model


def test_multi_hop_chain_then_finish(recs, monkeypatch):
    actions = [
        {"tool": "query", "args": {"path": "structured",
            "filters": [{"field": "announcement_signals", "op": "contains", "value": "Dividend"}]}},
        {"tool": "extremum", "args": {"source": 1, "field": "financials.payout_amount", "mode": "argmax"}},
        {"tool": "query", "args": {"path": "structured",
            "filters": [{"field": "company_name", "op": "eq", "value": "Beta Ltd"}]}},
        {"tool": "finish", "args": {"answer": "Beta Ltd; also had a Board Meeting (d3)"}},
    ]
    monkeypatch.setattr(loop_mod, "call_model", _scripted(actions))
    res = run_agent("largest dividend payer's other announcements?", recs, today="2026-06-24")
    assert res.stopped_reason == "finish"
    assert "Beta" in res.answer
    assert len(res.trajectory) == 3           # finish is not a trajectory step
    assert res.trajectory[1].observation["items"][0]["company_name"] == "Beta Ltd"


def test_cap_stops_runaway_agent(recs, monkeypatch):
    never_finish = [{"tool": "query", "args": {"path": "structured", "filters": []}}] * 50
    monkeypatch.setattr(loop_mod, "call_model", _scripted(never_finish))
    res = run_agent("loops forever", recs, today="2026-06-24", max_iters=8)
    assert res.stopped_reason == "cap"
    assert len(res.trajectory) == 8
