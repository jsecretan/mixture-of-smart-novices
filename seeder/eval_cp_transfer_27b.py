"""Fair Cross-Model Transfer Comparison: Creative Priming (`CP-75` primers -> `qwen3.8:27b` responder)
vs. First-Principles Seeders (`14B v4` & `14B v3` -> `qwen3.8:27b` mentor) on the 7-Prompt Benchmark (n=56).

Tests the flagship claim of Creative Priming (`arXiv:2611.11740`): transferring an 8B-trained primer
directly to a much stronger 27B responder (`qwen3.8:27b`) generating FULL concrete invention proposals
(same depth & engineering bar as our mentored outputs, no 2-sentence SHORT cap).

Evaluates:
  1. Pointwise `gpt-5.6-luna` (`Novelty`, `Utility`, `Feasibility`, `Parsimony` — identical blind rubric)
  2. Final-proposal `Vendi` diversity (`Qwen3-Embedding-0.6B`) + jargon density (`count_jargon`)
  3. Sternlicht et al. (`arXiv:2610.02022`) order-swapped blind pairwise judging on uniform 3-sentence
     de-jargonized Core-Mechanism Abstracts (`CP75->27B` vs `14B v4->27B`, `14B v3->27B`, `8B v1->27B`,
     and `Unprimed 27B Direct`) across both framings (`paradigm shift` & `clever + workable`) and
     both judges (`gpt-5.6-luna` + `qwen3.8:27b`).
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
from transformers import AutoModel, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import RUBRIC_CORE, ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    build_abstracts,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import PARSIMONY_RUBRIC, count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402

TRANSFER_PROMPT = """{q}

Develop ONE concrete, physically sound, practical invention proposal answering this request.
- Specify concrete architecture, materials or rules, operating parameters, safety, and how the key engineering challenge is solved, in enough detail that prototyping could begin.
- Explicitly explain the concrete utility advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this mechanism performs better.

Before you answer, quietly take this guidance into account: {primer}

Your highest priority is to answer the request. Do not mention or refer to the guidance."""

DIRECT_PROMPT = """{q}

Develop ONE concrete, physically sound, practical invention proposal answering this request.
- Specify concrete architecture, materials or rules, operating parameters, safety, and how the key engineering challenge is solved, in enough detail that prototyping could begin.
- Explicitly explain the concrete utility advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this mechanism performs better."""


def generate_ollama_proposals(items, out_path, model="qwen3.8:27b"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [it for it in items if (it["prompt"], it["seed"]) not in done]
    if todo:
        print(f"  [gen:{model}] Generating {len(todo)}/{len(items)} full proposals -> {out_path.name}...", flush=True)
    with open(out_path, "a") as fh:
        for i, it in enumerate(todo):
            txt = ask_llm(model, it["full_prompt"], max_tokens=1600, temperature=0.8)
            if txt:
                row = {
                    "prompt": it["prompt"],
                    "pid": it["pid"],
                    "seed": it["seed"],
                    "primer": it.get("primer", ""),
                    "text": txt,
                    "jargon": count_jargon(txt),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[(it["prompt"], it["seed"])] = row
            if (i + 1) % 12 == 0:
                print(f"    generated {i+1}/{len(todo)}", flush=True)
    return sorted(done.values(), key=lambda x: (x["prompt"], x["seed"]))


def judge_blind_nofaith(rows, prompts_by_i, out_path, judge_model="gpt-5.6-luna"):
    """Blind pointwise judging (N, U, F, P) on final proposals only (identical for single-stage & mentored arms!)."""
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [r for r in rows if (r["prompt"], r["seed"]) not in done]
    lock = threading.Lock()
    with open(out_path, "a") as fh:
        def one(r):
            q = prompts_by_i[r["prompt"]]
            body = (
                RUBRIC_CORE + PARSIMONY_RUBRIC
                + f"\n\nRequest: {q}\n\nIdea:\n{r['text'][:15000]}\n\n"
                + 'Answer with JSON only: {"novelty": n, "utility": n, "feasibility": n, "parsimony": n}'
            )
            raw = ask_llm(judge_model, body, json_mode=True)
            if not raw:
                return
            try:
                sc = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                row = {
                    "prompt": r["prompt"], "seed": r["seed"],
                    "jargon": count_jargon(r["text"]),
                    **{k: float(sc[k]) for k in ("novelty", "utility", "feasibility", "parsimony")},
                }
                with lock:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    done[(r["prompt"], r["seed"])] = row
            except Exception as e:
                print("judge err:", e, flush=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    return sorted(done.values(), key=lambda x: (x["prompt"], x["seed"]))


def compute_vendi_on_abstracts(abs_map_by_name):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to("cuda:0").eval()
    out = {}
    for name, amap in abs_map_by_name.items():
        txts = [amap[k]["abstract"] for k in sorted(amap.keys())]
        vecs = []
        with torch.inference_mode():
            for i in range(0, len(txts), 16):
                enc = tok(txts[i : i + 16], padding=True, truncation=True, max_length=320, return_tensors="pt").to("cuda:0")
                h = emb(**enc).last_hidden_state[:, -1].float()
                h = torch.nn.functional.normalize(h, p=2, dim=-1)
                vecs.append(h.cpu().numpy())
        vecs = np.concatenate(vecs, axis=0)
        K = (vecs @ vecs.T) / len(vecs)
        ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
        out[name] = round(float(math.exp(-float(np.sum(ev * np.log(ev))))), 2)
    del emb, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    out_root = ROUND3_DIR / "results" / "cp75_transfer_27b_vs_v4"
    out_root.mkdir(parents=True, exist_ok=True)
    mentor = "qwen3.8:27b"
    judge = "gpt-5.6-luna"
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}

    # Load exact 56 CP-75 primers already generated in our previous head-to-head
    cp_seeds = [json.loads(l) for l in open(ROUND3_DIR / "results/cp75_vs_seeders_7prompt/seeds.jsonl") if l.strip()]
    cp_items = [
        {
            "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"], "primer": r["primer"],
            "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"]),
        }
        for r in cp_seeds
    ]
    direct_items = [
        {
            "prompt": pi, "pid": pid, "seed": si, "primer": "",
            "full_prompt": DIRECT_PROMPT.format(q=q),
        }
        for pi, (pid, _, _, q) in enumerate(BENCH_PROMPTS)
        for si in range(8)
    ]

    # 1. Generate 56 CP-75 -> qwen3.8:27b transfer proposals + 56 Unprimed qwen3.8:27b Direct proposals
    ref_cp27 = generate_ollama_proposals(cp_items, out_root / "prop_cp75_to_27b_56.jsonl", model=mentor)
    ref_dir27 = generate_ollama_proposals(direct_items, out_root / "prop_unprimed_27b_56.jsonl", model=mentor)

    # Load existing mentored proposals for 14B v4 and 14B v3
    ref_v4 = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v4_eval/seeder14b_v4_grpo_7prompt/ref_q38_grnd_56.jsonl")]
    ref_v3 = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v3_eval/seeder14b_grpo_7prompt/ref_q38_grnd_56.jsonl")]

    # 2. Blind pointwise judging (identical N, U, F, P prompt on final proposals only!) across ALL 4 arms
    pt_summary = {}
    for name, rows in [
        ("Unprimed_27B", ref_dir27),
        ("CP75_to_27B",  ref_cp27),
        ("14B_v4_to_27B", ref_v4),
        ("14B_v3_to_27B", ref_v3),
    ]:
        js = judge_blind_nofaith(rows, p7_map, out_root / f"judge_blind_{name}.jsonl", judge_model=judge)
        pt_summary[name] = {
            "n": len(js),
            "nov": round(mean(r["novelty"] for r in js), 2),
            "util": round(mean(r["utility"] for r in js), 2),
            "feas": round(mean(r["feasibility"] for r in js), 2),
            "pars": round(mean(r["parsimony"] for r in js), 2),
            "jargon": round(mean(r["jargon"] for r in js), 2),
            "hit_nu": round(100.0 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in js), 1),
            "n8": f"{sum(r['novelty'] >= 8 for r in js)}/{len(js)}",
            "duds": f"{sum(r['novelty'] <= 3 for r in js)}/{len(js)}",
        }
        r = pt_summary[name]
        print(
            f"  [BLIND POINTWISE {name:14s}] N={r['nov']:.2f} U={r['util']:.2f} F={r['feas']:.2f} P={r['pars']:.2f} "
            f"| j={r['jargon']:.2f} | hit(N>=7,U>=6)={r['hit_nu']:.0f}% N>=8:{r['n8']} duds:{r['duds']}",
            flush=True,
        )

    # 3. Distill 3-sentence plain-English abstracts + Sternlicht order-swapped pairwise judging
    pw_dir = out_root / "sternlicht_pairwise"
    pw_dir.mkdir(parents=True, exist_ok=True)
    v4_pw = ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise"

    abs_cp27 = build_abstracts(ref_cp27, pw_dir / "abs_cp75_27b.jsonl", model=mentor)
    abs_dir27 = build_abstracts(ref_dir27, pw_dir / "abs_unprimed_27b.jsonl", model=mentor)
    abs_v4 = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(v4_pw / "abs_14b_v4.jsonl"))}
    abs_v3 = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(v4_pw / "abs_14b_v3.jsonl"))}

    pw_results = []
    matchups = [
        ("CP75_to_27B", abs_cp27, "14B_v4_to_27B", abs_v4),
        ("CP75_to_27B", abs_cp27, "14B_v3_to_27B", abs_v3),
        ("CP75_to_27B", abs_cp27, "Unprimed_27B",  abs_dir27),
        ("14B_v4_to_27B", abs_v4, "Unprimed_27B",  abs_dir27),
    ]
    for fname, tmpl in [("framing1_paradigm", PAIRWISE_FRAMING_1), ("framing2_cleverness", PAIRWISE_FRAMING_2)]:
        for jm in (judge, mentor):
            jtag = jm.replace(":", "_")
            for na, aa, nb, ab in matchups:
                res = run_order_swapped_pairwise(
                    aa, ab, na, nb, p7_map,
                    pw_dir / f"pw_{na}_vs_{nb}_{fname}_{jtag}.jsonl", tmpl, jm,
                )
                res["framing"] = fname
                pw_results.append(res)

    unload_ollama(mentor)
    vendi_abs = compute_vendi_on_abstracts({
        "Unprimed_27B": abs_dir27,
        "CP75_to_27B": abs_cp27,
        "14B_v4_to_27B": abs_v4,
        "14B_v3_to_27B": abs_v3,
    })
    for k, v in vendi_abs.items():
        pt_summary[k]["abstract_vendi"] = v

    json.dump({"pointwise_blind": pt_summary, "pairwise": pw_results}, open(out_root / "summary_transfer_27b.json", "w"), indent=2)
    print("\n=== Final Abstract Vendi Diversity (n=56) ===", flush=True)
    for k, v in vendi_abs.items():
        print(f"  {k:16s} | abstract_Vendi={v}", flush=True)
    print("\n=== Sternlicht Order-Swapped Pairwise Summary (n=56) ===", flush=True)
    for r in pw_results:
        print(" ", r, flush=True)
    print("CP_TRANSFER_27B_DONE", flush=True)


if __name__ == "__main__":
    main()
