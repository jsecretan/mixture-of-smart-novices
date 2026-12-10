"""Step 1: Causal Test of Test-Time MAYA ("Just Outside the Box") Radial-Shell Selection on `14B v4` (n=56).

Instead of selecting seeds uniformly or initializing farthest-point dedup at `argmin(vecs @ centroid)`
(which actively picks `rho >= 1.85` Outer Space outliers where duds spike 3.7x to 43.6%), we oversample
3x (24 seeds/prompt) from `14B v4` and select 8 mutually diverse seeds sitting on the empirically
calibrated seed-space sweet-spot shell (`rho_star = 1.72, sigma = 0.28`) relative to each prompt's
Unprimed 27B typical cluster box (`mu_box`, `r_box`).

Apples-to-apples evaluation vs. Original `14B v4 -> 27B` and `CP-75 -> 27B`:
  - Identical `qwen3.8:27b` `MENTOR_GROUNDED` refinement (n=56)
  - Identical 3-sentence Core-Mechanism Abstracts, Causal-Efficacy Gate, Final Abstract Vendi
  - Independent Blind Pointwise `gpt-5.6-luna` (`N, U, F, P`, jargon, duds)
  - Sternlicht order-swapped pairwise (`F1` & `F2`, `gpt-5.6-luna`):
      `14B v4 (MAYA Shell)` vs. Original `14B v4` and vs. `CP-75 -> 27B`
  - Local Framing-2 Tournament Top-2: `P3_MAYA` (pure `K=8`) and `P6_Hybrid_MAYA` (`8 v4-MAYA + 8 CP-75`)
"""
import argparse
import gc
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from naive_service import MENTOR_GROUNDED, is_bad_seed  # noqa: E402
from runner import generate_batch  # noqa: E402
from seeder.eval_cp_transfer_27b import (  # noqa: E402
    compute_vendi_on_abstracts,
    judge_blind_nofaith,
)
from seeder.eval_path_b_tournament import (  # noqa: E402
    run_efficacy_gate,
    select_top2_tournament,
    vendi_of_texts,
)
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    build_abstracts,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402


def embed_texts(emb, tok, texts, device="cuda:1"):
    vecs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=320, return_tensors="pt").to(device)
            h = emb(**enc).last_hidden_state[:, -1].float()
            vecs.append(torch.nn.functional.normalize(h, p=2, dim=-1).cpu().numpy())
    return np.concatenate(vecs, axis=0)


def sample_maya_shell_seeds(
    model_path, out_seeds_path, n_per_prompt=8, oversample=3, rho_star=1.72, sigma=0.28, div_w=0.55
):
    out_seeds_path = Path(out_seeds_path)
    if out_seeds_path.exists() and sum(1 for l in open(out_seeds_path) if l.strip()) >= len(BENCH_PROMPTS) * n_per_prompt:
        print(f"[maya-shell] Loaded cached shell-selected seeds from {out_seeds_path}", flush=True)
        return [json.loads(l) for l in open(out_seeds_path) if l.strip()]

    unload_ollama("qwen3.8:27b")
    print(f"[maya-shell] Loading 4-bit {model_path} on GPU 0 + Qwen3-Embedding-0.6B on GPU 1...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=qcfg, device_map={"": 0}).eval()

    emb_dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    emb_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to(emb_dev).eval()

    # Compute per-prompt typical box (mu_box, r_box) from Unprimed 27B abstracts
    unp = [json.loads(l) for l in open(ROUND3_DIR / "results/cp75_transfer_27b_vs_v4/sternlicht_pairwise/abs_unprimed_27b.jsonl") if l.strip()]
    u_vecs = embed_texts(emb, emb_tok, [r["abstract"] for r in unp], device=emb_dev)
    boxes = {}
    for p in range(len(BENCH_PROMPTS)):
        ui = [i for i, r in enumerate(unp) if r["prompt"] == p]
        mu = u_vecs[ui].mean(axis=0)
        mu /= np.linalg.norm(mu)
        r_box = float(np.percentile([1.0 - float(u_vecs[i] @ mu) for i in ui], 80))
        boxes[p] = (mu, max(1e-6, r_box))

    target_pool = n_per_prompt * oversample
    rows = []
    for pi, (pid, _, _, q) in enumerate(BENCH_PROMPTS):
        pool, sc, attempts = [], 3000 + pi * 100, 0
        while len(pool) < target_pool and attempts < target_pool * 3:
            k = min(4, target_pool - len(pool))
            outs = generate_batch(model, tok, q, n=k, max_new=240, temperature=0.90, top_p=0.92, seed=sc)
            sc += k
            attempts += k
            for txt in outs:
                txt = re.split(r"\n(?:Request:|User:|Prompt:|Token:)", txt)[0].strip()
                if not is_bad_seed(txt):
                    pool.append({"text": txt, "jargon": count_jargon(txt)})

        vecs = embed_texts(emb, emb_tok, [x["text"] for x in pool], device=emb_dev)
        mu, r_box = boxes[pi]
        rhos = np.array([(1.0 - float(v @ mu)) / r_box for v in vecs], dtype=np.float32)
        shell_sc = np.exp(-0.5 * ((rhos - rho_star) / sigma) ** 2)
        j_pen = np.array([0.04 * max(0, x["jargon"] - 1) for x in pool], dtype=np.float32)

        # Greedy MAYA-Shell + Mutual Diversity selection (start at PEAK shell, NOT outer space!)
        selected = [int(np.argmax(shell_sc - j_pen))]
        while len(selected) < min(n_per_prompt, len(pool)):
            max_sim = (vecs @ vecs[selected].T).max(axis=1)
            scores = shell_sc - div_w * max_sim - j_pen
            for si in selected:
                scores[si] = -99.0
            selected.append(int(np.argmax(scores)))

        sel_rhos = [float(rhos[idx]) for idx in selected]
        print(
            f"  [{pid:18s}] pool={len(pool)} (pool_rho={rhos.mean():.2f}) -> sel_rho={mean(sel_rhos):.2f} "
            f"[{min(sel_rhos):.2f}..{max(sel_rhos):.2f}] avg_j={mean(pool[idx]['jargon'] for idx in selected):.2f}",
            flush=True,
        )
        for rank, idx in enumerate(selected):
            rows.append({
                "prompt": pi, "pid": pid, "seed": rank,
                "text": pool[idx]["text"], "rho_seed": round(float(rhos[idx]), 3),
                "shell_score": round(float(shell_sc[idx]), 3), "seed_jargon": pool[idx]["jargon"],
            })

    out_seeds_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_seeds_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    del model, tok, emb, emb_tok
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def mentor_seeds(seeds, out_path, model="qwen3.8:27b"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [r for r in seeds if (r["prompt"], r["seed"]) not in done]
    if todo:
        print(f"  [mentor:{model}] Refining {len(todo)}/{len(seeds)} shell-selected seeds (MENTOR_GROUNDED)...", flush=True)
    with open(out_path, "a") as fh:
        for i, r in enumerate(todo):
            _, topic_desc, _, _ = BENCH_PROMPTS[r["prompt"]]
            txt = ask_llm(model, MENTOR_GROUNDED.format(topic_description=topic_desc, seed_text=r["text"]), max_tokens=1600, temperature=0.7)
            if txt:
                row = {
                    "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"],
                    "seed_text": r["text"], "rho_seed": r["rho_seed"],
                    "text": txt, "jargon": count_jargon(txt),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[(r["prompt"], r["seed"])] = row
            if (i + 1) % 12 == 0:
                print(f"    mentored {i+1}/{len(todo)}", flush=True)
    return sorted(done.values(), key=lambda x: (x["prompt"], x["seed"]))


def summarize_pw(rows):
    duds = sum(1 for r in rows if r["utility"] <= 2 or r["feasibility"] <= 2)
    return {
        "n": len(rows),
        "N": round(mean(r["novelty"] for r in rows), 2),
        "U": round(mean(r["utility"] for r in rows), 2),
        "F": round(mean(r["feasibility"] for r in rows), 2),
        "P": round(mean(r["parsimony"] for r in rows), 2),
        "jargon": round(mean(r["jargon"] for r in rows), 2),
        "duds": duds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged")
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "maya_shell_14bv4_testtime"))
    ap.add_argument("--rho-star", type=float, default=1.72)
    ap.add_argument("--sigma", type=float, default=0.28)
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}

    # 1. Sample 3x oversampled 14B v4 seeds & select 8/prompt on MAYA shell
    seeds = sample_maya_shell_seeds(
        a.model, out_root / "maya_seeds_56.jsonl", n_per_prompt=8, oversample=3, rho_star=a.rho_star, sigma=a.sigma
    )

    # 2. Mentor with identical local qwen3.8:27b MENTOR_GROUNDED
    props = mentor_seeds(seeds, out_root / "maya_mentored_56.jsonl", model=a.mentor)

    # 3. Core-Mechanism Abstracts & Causal-Efficacy Gate
    print("\n=== Step 3: Core-Mechanism Abstracts & Causal-Efficacy Gate ===", flush=True)
    maya_abs = build_abstracts(props, out_root / "abs_maya_v4.jsonl", model=a.mentor)

    cp_dir = ROUND3_DIR / "results" / "cp75_transfer_27b_vs_v4"
    pb_dir = ROUND3_DIR / "results" / "path_b_tournament_eval"
    load_abs = lambda p: {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(p) if l.strip())}
    load_sc = lambda p: {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(p) if l.strip())}

    cp_abs = load_abs(cp_dir / "sternlicht_pairwise" / "abs_cp75_27b.jsonl")
    v4_abs = load_abs(ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise/abs_14b_v4.jsonl")
    dir_abs = load_abs(cp_dir / "sternlicht_pairwise" / "abs_unprimed_27b.jsonl")

    maya_pool = {
        f"MAYA_v4_to_27B__{r['prompt']}_{r['seed']}": {
            "uid": f"MAYA_v4_to_27B__{r['prompt']}_{r['seed']}", "src": "maya_v4",
            "prompt": r["prompt"], "seed": r["seed"],
            "abstract": maya_abs[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in props if (r["prompt"], r["seed"]) in maya_abs
    }
    maya_gates = run_efficacy_gate(maya_pool, p7_map, out_root / "maya_efficacy_gates.jsonl", model=a.mentor)
    base_gates = {r["uid"]: r for r in (json.loads(l) for l in open(pb_dir / "efficacy_gates_q38.jsonl") if l.strip())}
    all_gates = {**base_gates, **maya_gates}

    cp_props = [json.loads(l) for l in open(cp_dir / "prop_cp75_to_27b_56.jsonl") if l.strip()]
    cp_pool = {
        f"CP75_to_27B__{r['prompt']}_{r['seed']}": {
            "uid": f"CP75_to_27B__{r['prompt']}_{r['seed']}", "src": "cp75",
            "prompt": r["prompt"], "seed": r["seed"],
            "abstract": cp_abs[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in cp_props if (r["prompt"], r["seed"]) in cp_abs
    }

    # 4. Local Framing-2 Tournament for P3_MAYA (K=8) and P6_Hybrid_MAYA (8 MAYA_v4 + 8 CP-75)
    print("\n=== Step 4: Local Framing-2 Tournaments ===", flush=True)
    mcache_path = out_root / "local_tournament_matches.jsonl"
    mcache = {}
    for mp in [pb_dir / "tournament_cache_q38.jsonl", mcache_path]:
        if mp.exists():
            for l in open(mp):
                if l.strip():
                    r = json.loads(l)
                    mcache[r["k"]] = r["v"]

    selected = {}
    portfolios = {
        "P3_MAYA_v4_K8": lambda p: [maya_pool[f"MAYA_v4_to_27B__{p}_{s}"] for s in range(8)],
        "P6_Hybrid_MAYA_K16": lambda p: [maya_pool[f"MAYA_v4_to_27B__{p}_{s}"] for s in range(8)] + [cp_pool[f"CP75_to_27B__{p}_{s}"] for s in range(8)],
    }
    with open(mcache_path, "a") as mfh:
        for pname, fn in portfolios.items():
            sel, npass_tot = [], 0
            for pi in range(len(BENCH_PROMPTS)):
                top2, npass = select_top2_tournament(fn(pi), all_gates, p7_map[pi], mcache, mfh, model=a.mentor)
                npass_tot += npass
                for rank, c in enumerate(top2):
                    sel.append({**c, "rank": rank})
            selected[pname] = sel
            print(f"  [{pname}] gate_passed={npass_tot}/{len(BENCH_PROMPTS)*len(fn(0))}, mix={dict(Counter(c['src'] for c in sel))}", flush=True)

    unload_ollama(a.mentor)

    # 5. Final Abstract Vendi + Final Abstract rho distribution!
    print("\n=== Step 5: Final Abstract Vendi & Normalized Box Radius ===", flush=True)
    vendi_56 = compute_vendi_on_abstracts({
        "MAYA_14Bv4": maya_abs,
        "Orig_14Bv4": v4_abs,
        "CP75->27B": cp_abs,
        "Unprimed27B": dir_abs,
    })
    vendi_top2 = {pname: vendi_of_texts([c["abstract"] for c in sel]) for pname, sel in selected.items()}
    print(f"  Vendi (n=56): {vendi_56}", flush=True)
    print(f"  Vendi (Top-2 n=14): {vendi_top2}", flush=True)

    # 6. Independent Blind Pointwise & Sternlicht Pairwise (gpt-5.6-luna)
    print("\n=== Step 6: Independent Blind Pointwise & Sternlicht Pairwise (gpt-5.6-luna) ===", flush=True)
    maya_sc_list = judge_blind_nofaith(props, p7_map, out_root / "scores_maya_v4_luna.jsonl", judge_model=a.judge)
    maya_sc = {(r["prompt"], r["seed"]): r for r in maya_sc_list}
    v4_sc = load_sc(cp_dir / "judge_blind_14B_v4_to_27B.jsonl")
    cp_sc = load_sc(cp_dir / "judge_blind_CP75_to_27B.jsonl")

    pw56 = {
        "MAYA_14Bv4": summarize_pw(list(maya_sc.values())),
        "Orig_14Bv4": summarize_pw(list(v4_sc.values())),
        "CP75->27B": summarize_pw(list(cp_sc.values())),
    }
    for k, v in pw56.items():
        print(f"  [Pointwise n=56] {k:12s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/56 Vendi={vendi_56[k]}", flush=True)

    gate_rates = {
        "MAYA_14Bv4": f"{sum(1 for g in maya_gates.values() if g['pass'])}/56",
        "Orig_14Bv4": f"{sum(1 for u, g in base_gates.items() if u.startswith('14B_v4_to_27B__') and g['pass'])}/56",
        "CP75->27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('CP75_to_27B__') and g['pass'])}/56",
    }
    print(f"  [Causal-Efficacy Gate] {gate_rates}", flush=True)

    pw_luna = {}
    for bname, babs in [("Orig_14Bv4", v4_abs), ("CP75_27B", cp_abs)]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                maya_abs, babs, "MAYA_v4", bname, p7_map, out_root / f"pw_maya_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_luna[f"maya_vs_{bname}_{ftag}"] = res
            print(f"  [gpt-5.6-luna {ftag}] MAYA_v4 vs {bname}: {res['MAYA_v4_win_pct_decided']:.1f}% ({res['MAYA_v4_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    # Top-2 Tournament comparison vs P3_14Bv4_27B_K8 and P6_Hybrid_v4_CP_K16
    pb_ports = json.load(open(pb_dir / "summary_path_b.json"))["portfolios"]
    pid_to_i = {pid: i for i, (pid, _, _, _) in enumerate(BENCH_PROMPTS)}
    make_t2_new = lambda sl: {(c["prompt"], c["rank"]): {"prompt": c["prompt"], "seed": c["rank"], "abstract": c["abstract"]} for c in sl}
    make_t2_pb = lambda fl: {(pid_to_i[c["pid"]], int(c["rank"]) - 1): {"prompt": pid_to_i[c["pid"]], "seed": int(c["rank"]) - 1, "abstract": c["abstract"]} for c in fl}

    sc_by_uid = {f"MAYA_v4_to_27B__{k[0]}_{k[1]}": r for k, r in maya_sc.items()}
    sc_by_uid.update({f"CP75_to_27B__{k[0]}_{k[1]}": r for k, r in cp_sc.items()})

    top2_pw = {}
    for pname, sel in selected.items():
        rows = [sc_by_uid[c["uid"]] for c in sel]
        top2_pw[pname] = {**summarize_pw(rows), "vendi": vendi_top2[pname], "mix": dict(Counter(c["src"] for c in sel))}
        v = top2_pw[pname]
        print(f"  [Top-2 n=14] {pname:18s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/14 Vendi={v['vendi']} mix={v['mix']}", flush=True)

    pw_t2 = {}
    for aname, asel, bname, bsel in [
        ("P3_MAYA_v4_K8", selected["P3_MAYA_v4_K8"], "P3_14Bv4_27B_K8", pb_ports["P3_14Bv4_27B_K8"]["finalists"]),
        ("P6_Hybrid_MAYA_K16", selected["P6_Hybrid_MAYA_K16"], "P6_Hybrid_v4_CP_K16", pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"]),
    ]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                make_t2_new(asel), make_t2_pb(bsel), aname, bname, p7_map,
                out_root / f"pw_t2_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_t2[f"{aname}_vs_{bname}_{ftag}"] = res
            print(f"  [Top-2 gpt-5.6-luna {ftag}] {aname} vs {bname}: {res[f'{aname}_win_pct_decided']:.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T)", flush=True)

    summary = {
        "rho_star": a.rho_star, "sigma": a.sigma,
        "gate_rates": gate_rates, "vendi_56": vendi_56, "pointwise_56": pw56,
        "pw_luna_56": pw_luna, "top2_pointwise": top2_pw, "pw_top2": pw_t2,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    json.dump(summary, open(out_root / "maya_shell_summary.json", "w"), indent=2)
    print(f"\nMAYA_TESTTIME_DONE elapsed_min={summary['elapsed_min']} -> {out_root / 'maya_shell_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
