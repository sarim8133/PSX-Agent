from __future__ import annotations
from typing import Any
from psxq.executor import _resolve   # dotted-path field access, reused (DRY)
from psxq.models import Record


def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def op_aggregate(records: list[Record], field: str | None = None,
                 mode: str = "count") -> dict:
    if mode == "count":
        return {"mode": "count", "value": len(records)}
    if mode == "sum":
        vals = [_num(_resolve(r, field)) for r in records]
        vals = [v for v in vals if v is not None]
        return {"mode": "sum", "field": field, "value": sum(vals), "n": len(vals)}
    raise ValueError(f"unknown aggregate mode: {mode}")


def op_extremum(records: list[Record], field: str,
                mode: str = "argmax", k: int = 1) -> dict:
    keyed = [(r, _num(_resolve(r, field))) for r in records]
    keyed = [(r, v) for r, v in keyed if v is not None]
    # Tie-handling pre-commitment: doc_id ascending. Stable sort by doc_id first,
    # then by value; equal values preserve doc_id-ascending order.
    keyed.sort(key=lambda t: t[0].doc_id)
    keyed.sort(key=lambda t: t[1], reverse=(mode != "argmin"))
    n = k if mode == "top_k" else 1
    top = keyed[:n]
    return {
        "mode": mode,
        "field": field,
        "items": [{"doc_id": r.doc_id, "company_name": r.company_name, "value": v}
                  for r, v in top],
        "records": [r for r, _ in top],
    }


def op_set_op(left: list[Record], right: list[Record],
              mode: str = "difference", key: str = "company_name") -> dict:
    lkeys = {_resolve(r, key) for r in left}
    rkeys = {_resolve(r, key) for r in right}
    if mode == "intersection":
        keys = lkeys & rkeys
    elif mode == "difference":
        keys = lkeys - rkeys
    else:
        raise ValueError(f"unknown set_op mode: {mode}")
    return {"mode": mode, "key": key,
            "keys": sorted(k for k in keys if k is not None)}
