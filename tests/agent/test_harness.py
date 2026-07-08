import psxq.agent.eval.harness as H
from psxq.agent.eval.harness import classify_cell, run_agent_trial
from psxq.agent.types import AgentResult, Step, ToolCall


def test_classify_cell_four_quadrants():
    assert classify_cell(correct=True, milestones_full=True) == "correct"
    assert classify_cell(correct=True, milestones_full=False) == "luck"
    assert classify_cell(correct=False, milestones_full=True) == "reasoning_ok_answer_failed"
    assert classify_cell(correct=False, milestones_full=False) == "wrong"


def test_run_agent_trial_aggregates_by_category(monkeypatch, recs):
    gold = [
        {"id": "q1", "category": "multi_hop", "question": "?",
         "gold_answer_facts": "Beta", "milestones": [{"id": "m1", "type": "entity", "expect": "Beta Ltd"}]},
        {"id": "q2", "category": "extremum", "question": "?",
         "gold_answer_facts": "x", "milestones": [{"id": "m1", "type": "entity", "expect": "Nobody"}]},
    ]
    # q1: agent identifies Beta (milestone hit), judge says correct -> "correct"
    # q2: milestone missed, judge says wrong -> "wrong"
    traj_hit = [Step(call=ToolCall(tool="extremum", args={}),
                     observation={"items": [{"company_name": "Beta Ltd", "doc_id": "d2", "value": 9.0}],
                                  "result_doc_ids": ["d2"]})]
    fake_results = {
        "q1": AgentResult(question="?", answer="Beta Ltd", trajectory=traj_hit, stopped_reason="finish"),
        "q2": AgentResult(question="?", answer="??", trajectory=[], stopped_reason="cap"),
    }
    monkeypatch.setattr(H, "run_agent",
                        lambda q, r, today, client=None: fake_results[_qid_lookup(gold, q)])
    monkeypatch.setattr(H, "judge_answer",
                        lambda question, gold_answer_facts, answer, context, client=None:
                        {"correct": answer == "Beta Ltd", "grounded": True})

    out = run_agent_trial(gold, recs, today="2026-06-24")
    cells = {pq["id"]: pq["cell"] for pq in out["per_question"]}
    assert cells["q1"] == "correct"
    assert cells["q2"] == "wrong"
    assert out["category_correct"]["multi_hop"] == 1.0
    assert out["category_correct"]["extremum"] == 0.0
    assert out["nontermination"] == 1     # q2 hit the cap


def _qid_lookup(gold, question_text):
    # the fake run_agent gets the question string; map back via order
    return gold[_qid_lookup.calls]["id"] if False else _seq(gold)


_seq_state = {"i": 0}
def _seq(gold):
    qid = gold[_seq_state["i"]]["id"]
    _seq_state["i"] += 1
    return qid
