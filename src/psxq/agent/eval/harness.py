from __future__ import annotations
from psxq.models import Record
from psxq.generator import render_records
from psxq.eval.judge import judge_answer
from psxq.eval.metrics import aggregate
from psxq.agent.loop import run_agent
from psxq.agent.eval.milestones import check_milestones


def classify_cell(correct: bool, milestones_full: bool) -> str:
    if correct and milestones_full:
        return "correct"
    if correct and not milestones_full:
        return "luck"
    if not correct and milestones_full:
        # AMBIGUOUS (spec blind spot): synthesis error OR an unmilestoned-step
        # reasoning error. Milestones cannot distinguish these; needs manual review.
        return "reasoning_ok_answer_failed"
    return "wrong"


def _context_records(trajectory, records: list[Record]) -> list[Record]:
    by_id = {r.doc_id: r for r in records}
    seen, ctx = set(), []
    for s in trajectory:
        for d in (s.observation or {}).get("result_doc_ids", []):
            if d in by_id and d not in seen:
                seen.add(d)
                ctx.append(by_id[d])
    return ctx


def run_agent_trial(gold: list[dict], records: list[Record], today: str,
                    client=None) -> dict:
    per_q, cat_hits = [], {}
    cell_counts = {"correct": 0, "luck": 0, "reasoning_ok_answer_failed": 0, "wrong": 0}
    nontermination = 0

    for qi, q in enumerate(gold, 1):
        print(f"  [{qi}/{len(gold)}] {q['id']} ...", flush=True)
        res = run_agent(q["question"], records, today=today, client=client)
        if res.stopped_reason == "cap":
            nontermination += 1
        ms = check_milestones(q.get("milestones", []), res.trajectory)
        ctx = render_records(_context_records(res.trajectory, records))
        j = judge_answer(q["question"], q["gold_answer_facts"], res.answer, ctx, client=client)
        correct = bool(j["correct"])
        cell = classify_cell(correct, ms["coverage"] == 1.0)
        cell_counts[cell] += 1
        cat = q.get("category", "uncategorized")
        cat_hits.setdefault(cat, []).append(1.0 if correct else 0.0)
        per_q.append({"id": q["id"], "category": cat, "correct": correct,
                      "milestones": ms, "cell": cell,
                      "stopped_reason": res.stopped_reason,
                      "n_steps": len(res.trajectory)})

    return {
        "per_question": per_q,
        "category_correct": {c: sum(v) / len(v) for c, v in cat_hits.items()},
        "cell_counts": cell_counts,
        "ambiguous_cell": cell_counts["reasoning_ok_answer_failed"],
        "nontermination": nontermination,
        "overall_correct": sum(p["correct"] for p in per_q) / len(per_q) if per_q else 0.0,
    }


def run_agent_eval(gold: list[dict], records: list[Record], today: str,
                   trials: int = 3, client=None) -> dict:
    runs = []
    for t in range(1, trials + 1):
        print(f"\n=== Trial {t}/{trials} ===", flush=True)
        runs.append(run_agent_trial(gold, records, today=today, client=client))
    cats = sorted({c for r in runs for c in r["category_correct"]})
    return {
        "trials": trials,
        "overall_correct": aggregate([r["overall_correct"] for r in runs]),
        "category_correct": {
            c: aggregate([r["category_correct"].get(c, 0.0) for r in runs]) for c in cats},
        "ambiguous_cell": aggregate([r["ambiguous_cell"] for r in runs]),
        "nontermination": aggregate([r["nontermination"] for r in runs]),
        "runs": runs,
    }
