from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    thought: str = ""
    tool: str                              # query | aggregate | extremum | set_op | finish
    args: dict[str, Any] = Field(default_factory=dict)


class Step(BaseModel):
    call: ToolCall
    observation: Any = None                # JSON-able summary of the tool result


class AgentResult(BaseModel):
    question: str
    answer: str = ""
    trajectory: list[Step] = Field(default_factory=list)
    stopped_reason: str = ""               # "finish" | "cap"
