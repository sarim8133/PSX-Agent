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
