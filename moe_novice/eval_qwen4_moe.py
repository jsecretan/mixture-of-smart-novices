"""Mentor & blind-judge Qwen4-35B-A3B zero-training MoE routing conditions vs. baseline & random control.

Uses:
  - Local Ollama `qwen3.8:27b` ($0) with Appendix A `MENTOR_PAPER` verbatim
  - Independent blind `gpt-5.6-luna` with Appendix E rubric verbatim (both raw seeds and mentored proposals)
"""
import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import judge_items, mentor_seeds, summarize_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default=str(ROUND3_DIR / "results" / "qwen4_moe_probe"))
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--conditions", nargs="+", default=["baseline", "cross_domain_med", "domain_mask_64"])
    ap.add_argument("--raw-only", nargs="*", default=["random_mask_32", "domain_mask_32", "domain_mask_32_lowsh"])
    ap.add_argument("--mentor-workers", type=int, default=2)
    a = ap.parse_args()

    probe_dir = Path(a.probe_dir)
    eval_dir = probe_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def agg(rows):
        out = {"n": len(rows)}
        for k in ("novelty", "utility", "feasibility", "faithfulness"):
            vals = [r[k] for r in rows if k in r]
            if vals:
                out[k] = round(mean(vals), 2)
        out["hit_rate"] = round(mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in rows), 3)
        out["n_ge_8"] = sum(1 for r in rows if r["novelty"] >= 8)
        out["duds"] = sum(1 for r in rows if r["novelty"] <= 3)
        return out

    report = {}
    for cname in a.raw_only:
        seeds = [json.loads(l) for l in (probe_dir / f"seeds_{cname}.jsonl").read_text().splitlines() if l.strip()]
        j_raw = judge_items(seeds, "dental", eval_dir / f"judge_raw_{cname}.jsonl", with_faithfulness=False, judge_model=a.judge, workers=8)
        duds_raw = sum(1 for r in j_raw if r["novelty"] <= 3)
        print("  RAW-ONLY:", summarize_scores(j_raw, f"{cname}_raw"), f" duds={duds_raw}/{len(j_raw)}", flush=True)
        report[cname] = {"raw": agg(j_raw)}

    for cname in a.conditions:
        seeds = [json.loads(l) for l in (probe_dir / f"seeds_{cname}.jsonl").read_text().splitlines() if l.strip()]
        print(f"\n=== [{cname}] Blind judging raw with {a.judge} ===", flush=True)
        j_raw = judge_items(seeds, "dental", eval_dir / f"judge_raw_{cname}.jsonl", with_faithfulness=False, judge_model=a.judge, workers=8)
        duds_raw = sum(1 for r in j_raw if r["novelty"] <= 3)
        print("  RAW     :", summarize_scores(j_raw, f"{cname}_raw"), f" duds={duds_raw}/{len(j_raw)}", flush=True)

        print(f"=== [{cname}] Mentoring {len(seeds)} seeds with {a.mentor} (workers={a.mentor_workers}) ===", flush=True)
        t1 = time.time()
        mentored = mentor_seeds(seeds, "dental", eval_dir / f"mentored_{cname}.jsonl", mentor_model=a.mentor, workers=a.mentor_workers)
        print(f"  Mentored {len(mentored)}/{len(seeds)} in {time.time()-t1:.1f}s", flush=True)

        print(f"=== [{cname}] Blind judging mentored with {a.judge} ===", flush=True)
        j_men = judge_items(mentored, "dental", eval_dir / f"judge_mentored_{cname}.jsonl", with_faithfulness=True, judge_model=a.judge, workers=8)
        duds_men = sum(1 for r in j_men if r["novelty"] <= 3)
        print("  MENTORED:", summarize_scores(j_men, f"{cname}_men"), f" duds={duds_men}/{len(j_men)}", flush=True)

        report[cname] = {"raw": agg(j_raw), "mentored": agg(j_men)}

    json.dump(report, open(eval_dir / "eval_summary.json", "w"), indent=2)
    print(f"\nQWEN4_MOE_EVAL_DONE total_min={(time.time()-t0)/60:.2f} -> {eval_dir / 'eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
