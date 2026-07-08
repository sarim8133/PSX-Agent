from __future__ import annotations
import json
from typing import Any
from psxq.planner import strip_fences      # reused optional-fence stripping
from psxq.executor import execute
from psxq.models import QueryPlan, Record
from psxq.agent.types import ToolCall
from psxq.agent import ops


def parse_action(raw: str) -> ToolCall:
    s = strip_fences(raw)
    start = s.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in model output: {s!r}")
    obj, _ = json.JSONDecoder().raw_decode(s, start)
    return ToolCall(**obj)


def _src(args: dict, results: list[list[Record]]) -> list[Record]:
    """Resolve a 1-based 'source' step reference to its produced record-set."""
    idx = int(args["source"]) - 1
    if idx < 0 or idx >= len(results):
        raise ValueError(f"source step {args.get('source')} out of range")
    return results[idx]


def dispatch(call: ToolCall, results: list[list[Record]],
             records: list[Record]) -> tuple[dict, list[Record] | None]:
    rid = len(results) + 1
    t = call.tool

    if t == "query":
        plan = QueryPlan(**{"path": call.args.get("path", "structured"),
                            "filters": call.args.get("filters", [])})
        produced = execute(plan, records)
        return ({"result_id": rid, "count": len(produced),
                 "result_doc_ids": [r.doc_id for r in produced]}, produced)

    if t == "extremum":
        out = ops.op_extremum(_src(call.args, results), field=call.args["field"],
                              mode=call.args.get("mode", "argmax"),
                              k=int(call.args.get("k", 1)))
        return ({"result_id": rid, "items": out["items"],
                 "result_doc_ids": [r.doc_id for r in out["records"]]}, out["records"])

    if t == "aggregate":
        out = ops.op_aggregate(_src(call.args, results),
                               field=call.args.get("field"),
                               mode=call.args.get("mode", "count"))
        return ({"result_id": rid, **out}, None)

    if t == "set_op":
        out = ops.op_set_op(_src({"source": call.args["left"]}, results),
                            _src({"source": call.args["right"]}, results),
                            mode=call.args.get("mode", "difference"),
                            key=call.args.get("key", "company_name"))
        return ({"result_id": rid, **out}, None)

    raise ValueError(f"unknown tool: {t}")
