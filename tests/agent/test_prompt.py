from psxq.agent.prompt import AGENT_PROMPT, render_history
from psxq.agent.types import ToolCall, Step


def test_render_history_empty():
    assert render_history([]) == "(no steps yet)"


def test_render_history_lists_steps():
    steps = [Step(call=ToolCall(tool="query", args={"path": "structured"}),
                  observation={"result_id": 1, "count": 2, "result_doc_ids": ["d1", "d2"]})]
    out = render_history(steps)
    assert "step 1" in out
    assert "query" in out
    assert "d1" in out


def test_prompt_fills_without_keyerror():
    text = AGENT_PROMPT.format(question="Q?", today="2026-06-24",
                               history="(no steps yet)", nonce="123")
    assert "Q?" in text and "2026-06-24" in text
