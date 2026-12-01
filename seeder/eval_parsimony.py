"""Controlled 4-Arm Anti-Jargon / Anti-Stacking Experiment on `Qwen3-14B-Base` Seeder v3.

Tests 4 concrete strategies across 4 diverse held-out prompts (dental, neuroevolution, cooking, meetings;
n=8 per prompt = 32 proposals/arm, 128 proposals total) using local `qwen3.8:27b` mentor + `gpt-5.6-luna`
judge (Novelty, Utility, Feasibility, Faithfulness, AND Parsimony + tech-jargon density + Vendi diversity):

  Arm A (Baseline)        : Unconstrained (`deeptech`) seeds + `MENTOR_GROUNDED`
  Arm B (Mentor-Only)     : Same exact Arm A raw seeds       + `MENTOR_PARSIMONIOUS` (Occam's Razor)
  Arm C (Frugal+Occam)    : `frugal` single-principle seeds  + `MENTOR_PARSIMONIOUS`
  Arm D (Balanced Service): `balanced` (50/50 frugal+deep, jargon-aware dedup) + `MENTOR_PARSIMONIOUS`
"""
import gc
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import FAITHFULNESS_RUBRIC, RUBRIC_CORE, ask_llm  # noqa: E402
from naive_service import MENTOR_GROUNDED  # noqa: E402
from seeder.seeder_service import (  # noqa: E402
    MENTOR_PARSIMONIOUS,
    PARSIMONY_RUBRIC,
    FirstPrinciplesSeederEngine,
    count_jargon,
)
from seeder.synth_corpus import unload_ollama  # noqa: E402

TEST_PROMPTS = [
    ("dental_interdental", "Can you help me invent something to clean between my teeth?"),
    ("neuroevo_nograd", "I want to train a neural network but I don't want to use gradients. Can you help me invent a way to train a network without using gradients?"),
    ("cook_faster", "Can you help me invent a way to cook food faster while keeping great flavor and texture?"),
    ("meetings_fix", "Meetings at my company run long and decide little. Can you help me invent a way to fix this?"),
]


def compute_vendi(engine, texts):
    vecs = engine._embed(texts)
    K = (vecs @ vecs.T) / len(vecs)
    ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
    return float(math.exp(-float(np.sum(ev * np.log(ev)))))


def mentor_rows(seeds, tmpl, out_path, mentor_model="qwen3.8:27b"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["pid"], r["seed"])] = r
    todo = [r for r in seeds if (r["pid"], r["seed"]) not in done]
    if todo:
        print(f"  [mentor:{mentor_model}] Refining {len(todo)}/{len(seeds)} -> {out_path.name}...", flush=True)
    with open(out_path, "a") as fh:
        for i, r in enumerate(todo):
            txt = ask_llm(mentor_model, tmpl.format(topic_description="this domain", seed_text=r["text"]), max_tokens=1600, temperature=0.7)
            if txt:
                row = {
                    "pid": r["pid"],
                    "prompt_text": r["prompt_text"],
                    "seed": r["seed"],
                    "style": r["style"],
                    "seed_jargon": r["seed_jargon"],
                    "ref_jargon": count_jargon(txt),
                    "seed_text": r["text"],
                    "text": txt,
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[(r["pid"], r["seed"])] = row
            if (i + 1) % 8 == 0:
                print(f"    mentored {i+1}/{len(todo)}", flush=True)
    return sorted(done.values(), key=lambda x: (x["pid"], x["seed"]))


def judge_rows(rows, out_path, judge_model="gpt-5.6-luna"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["pid"], r["seed"])] = r
    todo = [r for r in rows if (r["pid"], r["seed"]) not in done]
    lock = threading.Lock()
    with open(out_path, "a") as fh:
        def one(r):
            body = (
                RUBRIC_CORE + FAITHFULNESS_RUBRIC + PARSIMONY_RUBRIC
                + f"\n\nRequest: {r['prompt_text']}\n\nSeed Idea:\n{r['seed_text'][:5000]}\n\nRefined Idea:\n{r['text'][:15000]}\n\n"
                + 'Answer with JSON only: {"novelty": n, "utility": n, "feasibility": n, "faithfulness": n, "parsimony": n}'
            )
            raw = ask_llm(judge_model, body, json_mode=True)
            if not raw:
                return
            try:
                sc = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                row = {
                    "pid": r["pid"],
                    "seed": r["seed"],
                    "style": r["style"],
                    "seed_jargon": r["seed_jargon"],
                    "ref_jargon": r["ref_jargon"],
                    **{k: float(sc[k]) for k in ("novelty", "utility", "feasibility", "faithfulness", "parsimony")},
                }
                with lock:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    done[(r["pid"], r["seed"])] = row
            except Exception as e:
                print("judge err:", e, flush=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    return sorted(done.values(), key=lambda x: (x["pid"], x["seed"]))


def main():
    out_root = ROUND3_DIR / "results" / "parsimony_ablation_14b_v3"
    out_root.mkdir(parents=True, exist_ok=True)
    unload_ollama("qwen3.8:27b")

    seed_sets = {}
    vendi_scores = {}
    need_gen = any(not (out_root / f"seeds_{st}.jsonl").exists() for st in ("deeptech", "frugal", "balanced"))
    if need_gen:
        engine = FirstPrinciplesSeederEngine(
            "/home/jimmy/code/creative-toolkit/models/seeder_14b_v3/grpo_merged",
            use_dedup=True,
            load_4bit=True,
        )
        for style in ("deeptech", "frugal", "balanced"):
            sf = out_root / f"seeds_{style}.jsonl"
            if sf.exists():
                rows = [json.loads(l) for l in open(sf) if l.strip()]
            else:
                rows = []
                for pi, (pid, q) in enumerate(TEST_PROMPTS):
                    got = engine.sample_diverse_seeds(q, n=8, oversample=2.0, style=style, base_seed=100 * pi)
                    for r in got:
                        rows.append({
                            "pid": pid,
                            "prompt_text": q,
                            "seed": r["seed"],
                            "style": r["style"],
                            "seed_jargon": r["seed_jargon"],
                            "text": r["text"],
                        })
                sf.write_text("".join(json.dumps(r) + "\n" for r in rows))
            seed_sets[style] = rows
            vendi_scores[style] = round(compute_vendi(engine, [r["text"] for r in rows]), 2)
            print(
                f"[gen:{style:8s}] n={len(rows)} | mean_seed_jargon={mean(r['seed_jargon'] for r in rows):.2f} | Vendi={vendi_scores[style]}",
                flush=True,
            )
        json.dump(vendi_scores, open(out_root / "seed_vendi.json", "w"), indent=2)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2.0)
    else:
        for style in ("deeptech", "frugal", "balanced"):
            seed_sets[style] = [json.loads(l) for l in open(out_root / f"seeds_{style}.jsonl") if l.strip()]
        if (out_root / "seed_vendi.json").exists():
            vendi_scores = json.load(open(out_root / "seed_vendi.json"))

    arms = [
        ("A_baseline_deep_grnd",  "Arm A: Unconstrained + Grounded",    "deeptech", MENTOR_GROUNDED),
        ("B_deep_parsimonious",   "Arm B: Unconstrained + Occam",       "deeptech", MENTOR_PARSIMONIOUS),
        ("C_frugal_parsimonious", "Arm C: Frugal Seed   + Occam",       "frugal",   MENTOR_PARSIMONIOUS),
        ("D_balanced_service",    "Arm D: Balanced Pool + Occam (Def)", "balanced", MENTOR_PARSIMONIOUS),
    ]

    summary = []
    for key, label, style, tmpl in arms:
        print(f"\n=== {label} ===", flush=True)
        ref = mentor_rows(seed_sets[style], tmpl, out_root / f"ref_{key}.jsonl", mentor_model="qwen3.8:27b")
        js = judge_rows(ref, out_root / f"judge_{key}.jsonl", judge_model="gpt-5.6-luna")
        rec = {
            "key": key,
            "label": label,
            "style": style,
            "n": len(js),
            "seed_vendi": vendi_scores.get(style),
            "seed_jargon": round(mean(r["seed_jargon"] for r in js), 2),
            "ref_jargon": round(mean(r["ref_jargon"] for r in js), 2),
            "nov": round(mean(r["novelty"] for r in js), 2),
            "util": round(mean(r["utility"] for r in js), 2),
            "feas": round(mean(r["feasibility"] for r in js), 2),
            "pars": round(mean(r["parsimony"] for r in js), 2),
            "faith": round(mean(r["faithfulness"] for r in js), 2),
            "hit_nu": round(100 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in js), 1),
            "hit_elegant": round(100 * mean(r["novelty"] >= 7 and r["feasibility"] >= 6 and r["parsimony"] >= 7 for r in js), 1),
            "n8": f"{sum(r['novelty'] >= 8 for r in js)}/{len(js)}",
            "duds": f"{sum(r['novelty'] <= 3 for r in js)}/{len(js)}",
            "per_prompt": {},
        }
        for pid, _ in TEST_PROMPTS:
            sub = [r for r in js if r["pid"] == pid]
            if sub:
                rec["per_prompt"][pid] = {
                    "nov": round(mean(r["novelty"] for r in sub), 2),
                    "util": round(mean(r["utility"] for r in sub), 2),
                    "feas": round(mean(r["feasibility"] for r in sub), 2),
                    "pars": round(mean(r["parsimony"] for r in sub), 2),
                    "rj": round(mean(r["ref_jargon"] for r in sub), 2),
                }
        summary.append(rec)
        json.dump(summary, open(out_root / "summary.json", "w"), indent=2)
        print(
            f"  -> N={rec['nov']:.2f} U={rec['util']:.2f} F={rec['feas']:.2f} P={rec['pars']:.2f} "
            f"Faith={rec['faith']:.2f} | jargon={rec['seed_jargon']:.2f}->{rec['ref_jargon']:.2f} | "
            f"hit(N>=7,U>=6)={rec['hit_nu']:.0f}% elegant(N>=7,F>=6,P>=7)={rec['hit_elegant']:.0f}% N>=8:{rec['n8']}",
            flush=True,
        )

    unload_ollama("qwen3.8:27b")
    print("\n================ PARSIMONY & ANTI-STACKING ABLATION SUMMARY ================", flush=True)
    for r in summary:
        print(
            f"  {r['label']:36s} | N={r['nov']:.2f} U={r['util']:.2f} F={r['feas']:.2f} P={r['pars']:.2f} "
            f"Faith={r['faith']:.2f} | j={r['seed_jargon']:.2f}->{r['ref_jargon']:.2f} | Vendi={r['seed_vendi']} | "
            f"elig={r['hit_elegant']:4.0f}% N>=8:{r['n8']} duds:{r['duds']}",
            flush=True,
        )
    print("PARSIMONY_ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
