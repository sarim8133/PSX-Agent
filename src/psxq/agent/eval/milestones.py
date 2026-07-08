from __future__ import annotations
from psxq.agent.types import Step


def _entities(trajectory: list[Step]) -> set[str]:
    found: set[str] = set()
    for s in trajectory:
        obs = s.observation or {}
        for item in obs.get("items", []):
            if item.get("company_name") is not None:
                found.add(item["company_name"])
    return found


def _doc_sets(trajectory: list[Step]) -> list[set[str]]:
    sets = []
    for s in trajectory:
        obs = s.observation or {}
        if "result_doc_ids" in obs:
            sets.append(set(obs["result_doc_ids"]))
    return sets


def check_milestones(gold_milestones: list[dict], trajectory: list[Step]) -> dict:
    entities = _entities(trajectory)
    doc_sets = _doc_sets(trajectory)
    missed = []
    for m in gold_milestones:
        ok = False
        if m["type"] == "entity":
            ok = m["expect"] in entities
        elif m["type"] == "doc_set":
            ok = set(m["expect"]) in doc_sets
        else:
            raise ValueError(f"unknown milestone type: {m['type']}")
        if not ok:
            missed.append(m["id"])
    total = len(gold_milestones)
    hit = total - len(missed)
    return {"total": total, "hit": hit, "missed": missed,
            "coverage": (hit / total if total else 1.0)}
