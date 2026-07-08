from psxq.agent.eval.milestones import check_milestones
from psxq.agent.types import ToolCall, Step


def _traj():
    return [
        Step(call=ToolCall(tool="query", args={}),
             observation={"result_id": 1, "count": 2, "result_doc_ids": ["d1", "d2"]}),
        Step(call=ToolCall(tool="extremum", args={}),
             observation={"result_id": 2, "items": [{"doc_id": "d2", "company_name": "Beta Ltd", "value": 9.0}],
                          "result_doc_ids": ["d2"]}),
        Step(call=ToolCall(tool="query", args={}),
             observation={"result_id": 3, "count": 2, "result_doc_ids": ["d2", "d3"]}),
    ]


def test_all_milestones_hit():
    gold = [{"id": "m1", "type": "entity", "expect": "Beta Ltd"},
            {"id": "m2", "type": "doc_set", "expect": ["d2", "d3"]}]
    out = check_milestones(gold, _traj())
    assert out["coverage"] == 1.0
    assert out["missed"] == []


def test_missed_entity_milestone():
    gold = [{"id": "m1", "type": "entity", "expect": "Alpha Ltd"}]
    out = check_milestones(gold, _traj())
    assert out["coverage"] == 0.0
    assert out["missed"] == ["m1"]


def test_partial_coverage():
    gold = [{"id": "m1", "type": "entity", "expect": "Beta Ltd"},
            {"id": "m2", "type": "doc_set", "expect": ["d9"]}]
    out = check_milestones(gold, _traj())
    assert out["coverage"] == 0.5
    assert out["missed"] == ["m2"]
