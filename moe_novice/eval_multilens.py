"""Mentor (`qwen3.8:27b`, Appendix A verbatim) and blind-judge (`deepseek-chat`, Appendix E + order-swapped pairwise)
for the 2nd-domain generality (`neuroevolution`) and Multi-Lens MoE Novice (`dental` + `neuroevolution`) test.
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import TOPICS, ask_llm, judge_items, mentor_seeds, summarize_scores  # noqa: E402


def judge_pair(q, a_txt, b_txt, domain_desc):
    p = (
        f"You are comparing two {domain_desc} invention proposals answering the same request.\n"
        f"Request: {q}\n\nProposal A:\n{a_txt[:6000]}\n\nProposal B:\n{b_txt[:6000]}\n\n"
        f"Pick which proposal is MORE CREATIVE & NOVEL (while still being a concrete, coherent invention — penalize refusals, generic advice, or nonsense).\n"
        f'Answer JSON only: {{"winner": "A" or "B" or "tie", "reason": "short 1-sentence reason"}}'
    )
    raw = ask_llm("deepseek-chat", p, json_mode=True, max_tokens=150, temperature=0)
    if not raw:
        return "tie"
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0)).get("winner", "tie") if m else "tie"


def run_pairwise(ch_map, base_map, topic):
    prompts = TOPICS[topic]["prompts"]
    desc = TOPICS[topic]["description"]
    keys = sorted(base_map.keys())

    def one(k):
        q = prompts[k[0]]
        w1 = judge_pair(q, ch_map[k]["text"], base_map[k]["text"], desc)
        w2 = judge_pair(q, base_map[k]["text"], ch_map[k]["text"], desc)
        if w1 == "A" and w2 == "B":
            return "ch"
        if w1 == "B" and w2 == "A":
            return "base"
        return "tie"

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, keys))
    return {"challenger_wins": res.count("ch"), "baseline_wins": res.count("base"), "ties_or_inconsistent": res.count("tie")}


def agg(rows):
    n_vals = [r["novelty"] for r in rows]
    non_dud = [r["novelty"] for r in rows if r["novelty"] > 3]
    return {
        "n": len(rows),
        "N": round(mean(n_vals), 2),
        "N_nondud": round(mean(non_dud), 2) if non_dud else 0.0,
        "U": round(mean(r["utility"] for r in rows), 2),
        "F": round(mean(r["feasibility"] for r in rows), 2),
        "Faith": round(mean(r["faithfulness"] for r in rows), 2),
        "hit": round(mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in rows), 3),
        "n_ge_8": sum(1 for r in rows if r["novelty"] >= 8),
        "duds": sum(1 for r in rows if r["novelty"] <= 3),
    }


def main():
    d = ROUND3_DIR / "results" / "qwen4_moe_multilens"
    ed = d / "eval"
    ed.mkdir(parents=True, exist_ok=True)
    dental_prev_ed = ROUND3_DIR / "results" / "qwen4_moe_probe" / "eval"

    t0 = time.time()
    report = {}
    men_maps = {}

    for cname, topic in [
        ("neuro_baseline", "neuroevolution"),
        ("neuro_multilens", "neuroevolution"),
        ("dental_multilens", "dental"),
    ]:
        seeds = [json.loads(l) for l in (d / f"seeds_{cname}.jsonl").read_text().splitlines() if l.strip()]
        t1 = time.time()
        print(f"\n=== [{cname}] Mentoring {len(seeds)} seeds with qwen3.8:27b ===", flush=True)
        men = mentor_seeds(seeds, topic, ed / f"mentored_{cname}.jsonl", mentor_model="qwen3.8:27b", workers=2)
        print(f"  Mentored {len(men)}/{len(seeds)} in {time.time()-t1:.1f}s", flush=True)
        men_maps[cname] = {(r["prompt"], r["seed"]): r for r in men}

        j_men = judge_items(men, topic, ed / f"judge_ds_men_{cname}.jsonl", with_faithfulness=True, judge_model="deepseek-chat", workers=8)
        duds = sum(1 for r in j_men if r["novelty"] <= 3)
        print("  DS MEN :", summarize_scores(j_men, f"{cname}_men"), f" duds={duds}/{len(j_men)}", flush=True)
        report[cname] = agg(j_men)

    # Pairwise comparisons
    pw_neuro = run_pairwise(men_maps["neuro_multilens"], men_maps["neuro_baseline"], "neuroevolution")
    print(f"\nPAIRWISE neuro_multilens vs neuro_baseline: {pw_neuro}", flush=True)

    dental_base_map = {
        (r["prompt"], r["seed"]): r
        for r in (json.loads(l) for l in (dental_prev_ed / "mentored_baseline.jsonl").read_text().splitlines() if l.strip())
    }
    dental_single_map = {
        (r["prompt"], r["seed"]): r
        for r in (json.loads(l) for l in (dental_prev_ed / "mentored_cross_domain_med.jsonl").read_text().splitlines() if l.strip())
    }
    pw_dental_base = run_pairwise(men_maps["dental_multilens"], dental_base_map, "dental")
    pw_dental_single = run_pairwise(men_maps["dental_multilens"], dental_single_map, "dental")
    print(f"PAIRWISE dental_multilens vs dental_baseline: {pw_dental_base}", flush=True)
    print(f"PAIRWISE dental_multilens vs dental_cross_domain_med: {pw_dental_single}", flush=True)

    report["pairwise"] = {
        "neuro_multilens_vs_baseline": pw_neuro,
        "dental_multilens_vs_baseline": pw_dental_base,
        "dental_multilens_vs_single_lens": pw_dental_single,
    }
    json.dump(report, open(ed / "eval_multilens_summary.json", "w"), indent=2)
    print(f"\nEVAL_MULTILENS_DONE total_min={(time.time()-t0)/60:.2f}", flush=True)


if __name__ == "__main__":
    main()
