from __future__ import annotations
import time
from psxq.llm import call_model
from psxq.models import Record
from psxq.agent.prompt import AGENT_PROMPT, render_history
from psxq.agent.tools import parse_action, dispatch
from psxq.agent.types import AgentResult, Step


def run_agent(question: str, records: list[Record], today: str,
              client=None, max_iters: int = 8) -> AgentResult:
    results: list[list[Record]] = []
    trajectory: list[Step] = []

    for _ in range(max_iters):
        prompt = AGENT_PROMPT.format(question=question, today=today,
                                     history=render_history(trajectory),
                                     nonce=time.time_ns())
        call = parse_action(call_model(prompt, client=client))

        if call.tool == "finish":
            return AgentResult(question=question, answer=call.args.get("answer", ""),
                               trajectory=trajectory, stopped_reason="finish")

        try:
            obs, produced = dispatch(call, results, records)
        except Exception as e:
            obs, produced = {"error": str(e)}, None
        results.append(produced if produced is not None else [])
        trajectory.append(Step(call=call, observation=obs))

    return AgentResult(question=question, answer="", trajectory=trajectory,
                       stopped_reason="cap")
