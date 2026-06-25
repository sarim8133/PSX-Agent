from __future__ import annotations
"""
Synthetic end-to-end smoke test for the multi-hop agent loop.

Validates that loop.py + executor + op-tools actually orchestrate a 4-step
dependent chain: query → extremum → re-query → aggregate → finish.

No API key needed: call_model is scripted with canned realistic responses.

Run as pytest (CI):
    pytest tests/agent/test_smoke_multi_hop.py -v

Watch the full trajectory printed to stdout:
    python tests/agent/test_smoke_multi_hop.py
"""
import json
import psxq.agent.loop as loop_mod
from psxq.agent.loop import run_agent
from psxq.models import Record, Financials

# ---------------------------------------------------------------------------
# 15-record synthetic corpus: 5 companies, 3 announcements each, Q1 2024.
# Numbers are made up; shapes mirror real PSX data (dividend + board + other).
# ---------------------------------------------------------------------------
CORPUS: list[Record] = [
    # Engro Corporation: dividend 12.50 + board meeting + quarterly results
    Record(doc_id="d01", listing_date="2024-01-15", company_name="Engro Corporation",
           subject="Final cash dividend declared: PKR 12.50 per share",
           announcement_signals=["Dividend"], is_actionable_signal=True,
           financials=Financials(payout_amount=12.50, currency="PKR")),
    Record(doc_id="d02", listing_date="2024-02-20", company_name="Engro Corporation",
           subject="Board of directors meeting notice",
           announcement_signals=["Board Meeting"], is_actionable_signal=True),
    Record(doc_id="d12", listing_date="2024-03-18", company_name="Engro Corporation",
           subject="Quarterly financial results announcement",
           announcement_signals=["Financial Results"], is_actionable_signal=True),

    # Lucky Cement: dividend 8.00 + board meeting + EGM
    Record(doc_id="d03", listing_date="2024-01-22", company_name="Lucky Cement",
           subject="Interim dividend declared: PKR 8.00 per share",
           announcement_signals=["Dividend"], is_actionable_signal=True,
           financials=Financials(payout_amount=8.00, currency="PKR")),
    Record(doc_id="d04", listing_date="2024-03-10", company_name="Lucky Cement",
           subject="Extra-ordinary general meeting notice",
           announcement_signals=["EGM"], is_actionable_signal=True),
    Record(doc_id="d13", listing_date="2024-02-14", company_name="Lucky Cement",
           subject="Board of directors meeting",
           announcement_signals=["Board Meeting"], is_actionable_signal=True),

    # MCB Bank: dividend 4.00 + board meeting + rights issue
    Record(doc_id="d05", listing_date="2024-01-30", company_name="MCB Bank",
           subject="Cash dividend announced: PKR 4.00 per share",
           announcement_signals=["Dividend"], is_actionable_signal=True,
           financials=Financials(payout_amount=4.00, currency="PKR")),
    Record(doc_id="d06", listing_date="2024-02-28", company_name="MCB Bank",
           subject="Board meeting notice - quarterly results",
           announcement_signals=["Board Meeting"], is_actionable_signal=True),
    Record(doc_id="d14", listing_date="2024-03-25", company_name="MCB Bank",
           subject="Rights issue announcement",
           announcement_signals=["Rights Issue"], is_actionable_signal=True),

    # Systems Limited: board meeting + rights issue + dividend 2.50
    Record(doc_id="d07", listing_date="2024-01-08", company_name="Systems Limited",
           subject="Board of directors meeting notice",
           announcement_signals=["Board Meeting"], is_actionable_signal=True),
    Record(doc_id="d08", listing_date="2024-02-15", company_name="Systems Limited",
           subject="Rights issue: subscription open",
           announcement_signals=["Rights Issue"], is_actionable_signal=True),
    Record(doc_id="d09", listing_date="2024-03-20", company_name="Systems Limited",
           subject="Dividend declared: PKR 2.50 per share",
           announcement_signals=["Dividend"], is_actionable_signal=True,
           financials=Financials(payout_amount=2.50, currency="PKR")),

    # Hub Power Company: AGM + board meeting + dividend 6.00
    Record(doc_id="d10", listing_date="2024-02-10", company_name="Hub Power Company",
           subject="Annual general meeting notice",
           announcement_signals=["AGM"], is_actionable_signal=True),
    Record(doc_id="d11", listing_date="2024-03-05", company_name="Hub Power Company",
           subject="Board of directors meeting notice",
           announcement_signals=["Board Meeting"], is_actionable_signal=True),
    Record(doc_id="d15", listing_date="2024-01-20", company_name="Hub Power Company",
           subject="Interim dividend declared: PKR 6.00 per share",
           announcement_signals=["Dividend"], is_actionable_signal=True,
           financials=Financials(payout_amount=6.00, currency="PKR")),
]

QUESTION = (
    "Which company declared the highest cash dividend per share in Q1 2024? "
    "How many total announcements did that company make in Q1 2024?"
)

# Scripted LLM responses: realistic thoughts + correct tool calls for this corpus.
# Ground-truth trajectory (verified by hand against CORPUS above):
#   Step 1 query  → 5 dividend records: d01 d03 d05 d09 d15
#   Step 2 extremum argmax financials.payout_amount → Engro Corporation d01 (12.50)
#   Step 3 query  → 3 Engro Q1 announcements: d01 d02 d12
#   Step 4 aggregate count → 3
#   Step 5 finish
SCRIPTED_ACTIONS: list[dict] = [
    {
        "thought": "I need all dividend announcements in Q1 2024 to compare payout amounts.",
        "tool": "query",
        "args": {
            "path": "structured",
            "filters": [
                {"field": "announcement_signals", "op": "contains", "value": "Dividend"},
                {"field": "listing_date", "op": "between", "value": ["2024-01-01", "2024-03-31"]},
            ],
        },
    },
    {
        "thought": "5 dividend records found. Now find the company with the maximum payout_amount.",
        "tool": "extremum",
        "args": {"source": 1, "field": "financials.payout_amount", "mode": "argmax"},
    },
    {
        "thought": "Engro Corporation has the highest payout at 12.50. Now fetch all their Q1 announcements.",
        "tool": "query",
        "args": {
            "path": "structured",
            "filters": [
                {"field": "company_name", "op": "eq", "value": "Engro Corporation"},
                {"field": "listing_date", "op": "between", "value": ["2024-01-01", "2024-03-31"]},
            ],
        },
    },
    {
        "thought": "I have Engro Corporation's Q1 2024 announcements. Count them.",
        "tool": "aggregate",
        "args": {"source": 3, "mode": "count"},
    },
    {
        "thought": "Count is 3. I have all information needed.",
        "tool": "finish",
        "args": {
            "answer": (
                "Engro Corporation declared the highest cash dividend in Q1 2024 "
                "at PKR 12.50 per share (announcement d01, 2024-01-15). "
                "The company made 3 total announcements in Q1 2024: "
                "the dividend declaration, a board meeting notice, "
                "and a quarterly financial results announcement."
            )
        },
    },
]


def _scripted(actions: list[dict]):
    """Return a fake call_model that pops from a fresh copy of actions each call."""
    queue = [json.dumps(a) for a in actions]
    def fake(prompt, client=None, **kw):  # noqa: E306
        return queue.pop(0)
    return fake


def test_smoke_query_extremum_requery_aggregate(monkeypatch):
    """
    End-to-end multi-hop: query → extremum → re-query → aggregate → finish.

    Unlike test_loop.py (which monkeypatches sub-components), this test runs
    the real executor and op-tools unmodified — only call_model is scripted.
    Validates that state threads correctly across 4 dependent hops.
    """
    monkeypatch.setattr(loop_mod, "call_model", _scripted(SCRIPTED_ACTIONS))
    res = run_agent(QUESTION, CORPUS, today="2024-06-24")

    assert res.stopped_reason == "finish"
    assert "Engro" in res.answer
    assert len(res.trajectory) == 4  # finish is not a trajectory step

    # Step 1: query returns 5 dividend records from Q1 2024
    s1 = res.trajectory[0].observation
    assert s1["count"] == 5
    assert set(s1["result_doc_ids"]) == {"d01", "d03", "d05", "d09", "d15"}

    # Step 2: extremum correctly identifies Engro (highest payout 12.50)
    s2 = res.trajectory[1].observation
    assert s2["items"][0]["company_name"] == "Engro Corporation"
    assert s2["items"][0]["doc_id"] == "d01"
    assert s2["items"][0]["value"] == 12.50

    # Step 3: re-query returns exactly Engro's 3 Q1 announcements
    s3 = res.trajectory[2].observation
    assert s3["count"] == 3
    assert set(s3["result_doc_ids"]) == {"d01", "d02", "d12"}

    # Step 4: aggregate confirms count = 3
    s4 = res.trajectory[3].observation
    assert s4["mode"] == "count"
    assert s4["value"] == 3


# ---------------------------------------------------------------------------
# Human-readable runner — lets you *watch* the trajectory before committing
# to a paid eval run.
#
#   python tests/agent/test_smoke_multi_hop.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("SMOKE TEST  Multi-hop agent loop (scripted, no API key)")
    print("=" * 60)
    print(f"\nCorpus: {len(CORPUS)} records, 5 companies, Q1 2024")
    print(f"\nQuestion:\n  {QUESTION}\n")

    original = loop_mod.call_model
    loop_mod.call_model = _scripted(SCRIPTED_ACTIONS)
    try:
        res = run_agent(QUESTION, CORPUS, today="2024-06-24")
    finally:
        loop_mod.call_model = original

    for i, step in enumerate(res.trajectory, 1):
        call, obs = step.call, step.observation
        print(f"[Step {i}]  {call.tool}")
        if call.thought:
            print(f"  Thought : {call.thought}")
        for k, v in call.args.items():
            print(f"  {k:8}: {v}")
        if "count" in obs:
            ids = sorted(obs.get("result_doc_ids", []))
            print(f"  => {obs['count']} records: {', '.join(ids)}")
        if "items" in obs:
            for item in obs["items"]:
                print(f"  => {item['company_name']} ({item['doc_id']})  value={item['value']}")
        if "value" in obs and "mode" in obs and "count" not in obs:
            print(f"  => {obs['mode']} = {obs['value']}")
        print()

    print(f"Answer  : {res.answer}")
    print(f"Stopped : {res.stopped_reason}")
    print()

    checks = [
        ("stopped_reason == finish", res.stopped_reason == "finish"),
        ("4 trajectory steps", len(res.trajectory) == 4),
        ("Step 1: 5 dividend records found", res.trajectory[0].observation["count"] == 5),
        ("Step 2: extremum => Engro Corporation",
         res.trajectory[1].observation["items"][0]["company_name"] == "Engro Corporation"),
        ("Step 2: top value == 12.50",
         res.trajectory[1].observation["items"][0]["value"] == 12.50),
        ("Step 3: 3 Engro Q1 announcements", res.trajectory[2].observation["count"] == 3),
        ("Step 4: aggregate count == 3", res.trajectory[3].observation["value"] == 3),
        ("'Engro' in answer", "Engro" in res.answer),
    ]
    print("=" * 60)
    print("ASSERTIONS")
    print("=" * 60)
    passed = True
    for label, ok in checks:
        marker = "OK" if ok else "FAIL"
        print(f"  [{marker}]  {label}")
        if not ok:
            passed = False
    print()
    if passed:
        print("All assertions passed. Loop orchestration is correct.")
    else:
        print("ASSERTIONS FAILED — see above.")
        raise SystemExit(1)
