from __future__ import annotations
"""
Stratified harness validation: 3 engineered 2x2 cells plus the critical edge case.

What this validates that test_harness.py does not:
  check_milestones() correctly handles the *shapes* of milestones you actually
  write by hand in gold_agent.json — entity type and doc_set type — when fed
  realistic trajectory observation structures from the real dispatcher.

3 cells covered (+ wrong for completeness):
  correct                  — all milestones hit, answer right
  luck                     — milestones missed, answer right (agent guessed)
  reasoning_ok_answer_failed — all milestones hit, answer wrong (spec blind spot)
  wrong                    — milestones missed, answer wrong

Key edge case validated:
  An entity milestone is NOT satisfied by a query step that returns the entity's
  documents. _entities() only reads obs["items"] (extremum shape). Touching an
  entity's records is not the same as identifying it as the argmax winner.
  This is the "luck" invariant — the cell is meaningless if this check is wrong.

Run as pytest:
    pytest tests/agent/test_harness_stratified.py -v

Watch all 4 cases printed (no API key, no LLM):
    python tests/agent/test_harness_stratified.py
"""

from psxq.agent.types import Step, ToolCall
from psxq.agent.eval.milestones import check_milestones
from psxq.agent.eval.harness import classify_cell

# ---------------------------------------------------------------------------
# Gold milestones — written as they would appear in gold_agent.json
#
# Question: "Which company declared the highest cash dividend per share in Q1
# 2024? How many total announcements did that company make in Q1 2024?"
# Hand-verified answer: Engro Corporation, PKR 12.50/share, 3 announcements.
#
# m1: entity — Engro Corporation must appear in an extremum obs["items"].
#     Proves the agent ran the argmax, did not guess.
# m2: doc_set — Engro's 3 Q1 announcements must appear as an exact query result.
#     Proves the agent re-queried with the correct company name.
# ---------------------------------------------------------------------------
GOLD_MILESTONES = [
    {"id": "m1", "type": "entity", "expect": "Engro Corporation"},
    {"id": "m2", "type": "doc_set", "expect": ["d01", "d02", "d12"]},
]


def _step(tool: str, args: dict, obs: dict) -> Step:
    return Step(call=ToolCall(tool=tool, args=args), observation=obs)


# Observation shapes mirror real dispatcher output exactly (see tools.py dispatch)
_OBS_QUERY_DIVIDENDS = {
    "result_id": 1, "count": 5,
    "result_doc_ids": ["d01", "d03", "d05", "d09", "d15"],  # all 5 Q1 dividends
}
_OBS_EXTREMUM_ENGRO = {
    "result_id": 2,
    "items": [{"doc_id": "d01", "company_name": "Engro Corporation", "value": 12.5}],
    "result_doc_ids": ["d01"],
}
_OBS_REQUERY_ENGRO = {
    "result_id": 3, "count": 3,
    "result_doc_ids": ["d01", "d02", "d12"],  # Engro's 3 Q1 announcements
}
_OBS_AGGREGATE_3 = {"result_id": 4, "mode": "count", "value": 3}

STEP_QUERY_DIVIDENDS = _step("query",
    {"path": "structured", "filters": [
        {"field": "announcement_signals", "op": "contains", "value": "Dividend"},
        {"field": "listing_date", "op": "between", "value": ["2024-01-01", "2024-03-31"]},
    ]},
    _OBS_QUERY_DIVIDENDS)

STEP_EXTREMUM_ENGRO = _step("extremum",
    {"source": 1, "field": "financials.payout_amount", "mode": "argmax"},
    _OBS_EXTREMUM_ENGRO)

STEP_REQUERY_ENGRO = _step("query",
    {"path": "structured", "filters": [
        {"field": "company_name", "op": "eq", "value": "Engro Corporation"},
        {"field": "listing_date", "op": "between", "value": ["2024-01-01", "2024-03-31"]},
    ]},
    _OBS_REQUERY_ENGRO)

STEP_AGGREGATE_3 = _step("aggregate", {"source": 3, "mode": "count"}, _OBS_AGGREGATE_3)

# Full correct trajectory — all 4 hops, all milestones reachable
TRAJECTORY_FULL = [STEP_QUERY_DIVIDENDS, STEP_EXTREMUM_ENGRO, STEP_REQUERY_ENGRO, STEP_AGGREGATE_3]

# Luck trajectory — agent queried dividends then guessed "Engro" without extremum.
# STEP_QUERY_DIVIDENDS returns d01 (Engro's dividend doc) in result_doc_ids, but
# _entities() ignores result_doc_ids — it only reads obs["items"] (extremum shape).
# So m1 is missed even though Engro's document is present in the result.
TRAJECTORY_LUCK = [STEP_QUERY_DIVIDENDS]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_correct_cell():
    """Full trajectory + correct answer -> 'correct'."""
    ms = check_milestones(GOLD_MILESTONES, TRAJECTORY_FULL)
    assert ms["coverage"] == 1.0, f"expected full coverage, missed: {ms['missed']}"
    assert ms["missed"] == []
    assert classify_cell(correct=True, milestones_full=True) == "correct"


def test_luck_cell_and_entity_milestone_edge_case():
    """
    Milestones missed + correct answer -> 'luck'.

    Edge case: TRAJECTORY_LUCK contains STEP_QUERY_DIVIDENDS, which returns d01
    (Engro Corporation's dividend doc) in result_doc_ids. The entity milestone m1
    must NOT be satisfied by this, because _entities() only reads obs["items"]
    (the extremum observation shape). Touching Engro's documents != proving Engro
    is the argmax winner. If this test fails, the "luck" cell is broken.
    """
    ms = check_milestones(GOLD_MILESTONES, TRAJECTORY_LUCK)
    assert "m1" in ms["missed"], (
        "entity milestone should be missed — query obs never populates obs['items']"
    )
    assert "m2" in ms["missed"], (
        "doc_set milestone should be missed — {d01..d15} != {d01,d02,d12}"
    )
    assert ms["coverage"] < 1.0
    assert classify_cell(correct=True, milestones_full=False) == "luck"


def test_reasoning_ok_answer_failed_cell():
    """
    All milestones hit + wrong answer -> 'reasoning_ok_answer_failed'.

    This is the spec's documented blind spot. Manual disambiguation for this
    specific known case: the trajectory is complete (all 4 hops) and every
    milestone is hit. A wrong answer here is a SYNTHESIS FAILURE — the agent
    had all the right data in hand but assembled the final answer incorrectly.
    It is NOT an unmilestoned reasoning error (which would look like: milestones
    hit, but trajectory truncates before a required intermediate step, with the
    error in the gap between milestones). In the real eval, inspect the full
    trajectory when this cell fires — a truncated trajectory with milestones
    hit signals unmilestoned error; a full trajectory signals synthesis error.
    """
    ms = check_milestones(GOLD_MILESTONES, TRAJECTORY_FULL)
    assert ms["coverage"] == 1.0
    assert classify_cell(correct=False, milestones_full=True) == "reasoning_ok_answer_failed"


def test_wrong_cell():
    """Milestones missed + wrong answer -> 'wrong'."""
    ms = check_milestones(GOLD_MILESTONES, TRAJECTORY_LUCK)
    assert ms["coverage"] < 1.0
    assert classify_cell(correct=False, milestones_full=False) == "wrong"


# ---------------------------------------------------------------------------
# Human-readable runner — watch all 4 cells bucketed correctly.
#
#   python tests/agent/test_harness_stratified.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cases = [
        ("correct",                   TRAJECTORY_FULL, True),
        ("luck",                      TRAJECTORY_LUCK, True),
        ("reasoning_ok_answer_failed", TRAJECTORY_FULL, False),
        ("wrong",                     TRAJECTORY_LUCK, False),
    ]

    print("\n" + "=" * 60)
    print("HARNESS STRATIFICATION CHECK  (no API key, no LLM)")
    print("=" * 60)
    print(f"\nGold milestones:")
    for m in GOLD_MILESTONES:
        print(f"  {m['id']}  type={m['type']}  expect={m['expect']}")
    print()

    all_ok = True
    for expected_cell, traj, correct in cases:
        ms = check_milestones(GOLD_MILESTONES, traj)
        cell = classify_cell(correct=correct, milestones_full=(ms["coverage"] == 1.0))
        ok = cell == expected_cell
        if not ok:
            all_ok = False

        marker = "OK  " if ok else "FAIL"
        print(f"[{marker}]  expected={expected_cell:30s}  got={cell}")
        print(f"        traj={len(traj)} step(s)  coverage={ms['coverage']:.1f}"
              f"  correct={correct}  missed={ms['missed'] or 'none'}")

        if expected_cell == "reasoning_ok_answer_failed" and ok:
            print("        Disambiguation: full trajectory (all 4 hops), all milestones hit.")
            print("        Wrong answer => SYNTHESIS FAILURE, not unmilestoned reasoning error.")
            print("        (Unmilestoned error: milestones hit but trajectory truncates early.)")
        print()

    print("=" * 60)
    if all_ok:
        print("All 4 cells bucket correctly. Harness measures what it claims.")
    else:
        print("BUCKET MISMATCH — harness classification is broken.")
        raise SystemExit(1)
