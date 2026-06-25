from psxq.agent.types import ToolCall, Step, AgentResult


def test_toolcall_defaults():
    c = ToolCall(tool="query", args={"path": "structured", "filters": []})
    assert c.tool == "query"
    assert c.thought == ""
    assert c.args["path"] == "structured"


def test_agentresult_holds_trajectory():
    c = ToolCall(tool="finish", args={"answer": "x"})
    r = AgentResult(question="q", answer="x",
                    trajectory=[Step(call=c, observation={"k": 1})],
                    stopped_reason="finish")
    assert r.stopped_reason == "finish"
    assert r.trajectory[0].observation["k"] == 1
