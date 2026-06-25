from __future__ import annotations
import argparse
import json
from pathlib import Path
from psxq.corpus import load_corpus
from psxq.agent.eval.harness import run_agent_eval


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the PSX agent eval (mean+range over trials).")
    ap.add_argument("--corpus", required=True, help="path to extracted corpus JSON")
    ap.add_argument("--gold", required=True, help="path to gold_agent.json")
    ap.add_argument("--today", required=True, help="reference date YYYY-MM-DD")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    records = load_corpus(args.corpus)
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    out = run_agent_eval(gold, records, today=args.today, trials=args.trials)

    print(f"\n=== Agent eval ({out['trials']} trials) ===")
    oc = out["overall_correct"]
    print(f"overall correct: mean {oc['mean']:.3f} [{oc['min']:.3f}, {oc['max']:.3f}]")
    print("\nper-category correct (mean [min, max]):")
    for cat, a in out["category_correct"].items():
        print(f"  {cat:14s} {a['mean']:.3f} [{a['min']:.3f}, {a['max']:.3f}]")
    amb, nt = out["ambiguous_cell"], out["nontermination"]
    print(f"\nambiguous cell (milestones-hit + wrong, needs manual review): "
          f"mean {amb['mean']:.1f} [{amb['min']:.0f}, {amb['max']:.0f}]")
    print(f"non-termination (hit cap): mean {nt['mean']:.1f} [{nt['min']:.0f}, {nt['max']:.0f}]")


if __name__ == "__main__":
    main()
