from __future__ import annotations
from psxq.agent.types import Step

AGENT_PROMPT = """You are an agent answering a question about PSX corporate announcements.
Today is {today}. You work in steps. At EACH step output EXACTLY ONE JSON object
(no markdown fences) choosing one tool. You will see each tool's result before your
next step, so gather information across steps when one query is not enough.

TOOLS:
- query: run a structured filter over the corpus. Produces a new result set.
  args: {{"path": "structured", "filters": [{{"field": "...", "op": "...", "value": ...}}]}}
  Fields: company_name, subject, listing_date, document_date, announcement_signals
  (list of: Board Meeting, Closed Period, Book Closure, Dividend, Bonus Issue,
  Right Issue, General Meeting, Director Election, Profit Payment, Other),
  is_actionable_signal (bool), meeting_details.date/.time,
  closure_details.start_date/.end_date/.type,
  financials.payout_amount/.currency/.payment_due_date/.entitlement_record_date.
  Operators: eq, neq, in, contains, gt, gte, lt, lte, between, before, after.
  For announcement_signals use "contains" with one value.
- extremum: rank a prior result by a numeric field.
  args: {{"source": <step number>, "field": "financials.payout_amount",
          "mode": "argmax"|"argmin"|"top_k", "k": <int for top_k>}}
- aggregate: count or sum a prior result.
  args: {{"source": <step number>, "mode": "count"|"sum", "field": <field for sum>}}
- set_op: intersection/difference of two prior results, keyed on company.
  args: {{"left": <step number>, "right": <step number>,
          "mode": "intersection"|"difference", "key": "company_name"}}
- finish: give the final answer.
  args: {{"answer": "<concise answer grounded in what you found>"}}

Reference prior results by their step number. When you have enough, call finish.
Never invent values not present in tool results.

QUESTION: {question}

STEPS SO FAR:
{history}

Output ONE JSON object now: {{"thought": "...", "tool": "...", "args": {{...}}}}
[nonce:{nonce}]"""


def render_history(steps: list[Step]) -> str:
    if not steps:
        return "(no steps yet)"
    lines = []
    for i, s in enumerate(steps, start=1):
        lines.append(f"step {i}: tool={s.call.tool} args={s.call.args} -> {s.observation}")
    return "\n".join(lines)
