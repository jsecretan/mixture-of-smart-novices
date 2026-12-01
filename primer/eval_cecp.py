"""Stage 3 (CECP): Apples-to-Apples Transfer & Tournament Evaluation of `CECP -> qwen3.8:27b`
vs. `CP-75 -> 27B`, `Unprimed 27B`, `14B v4 -> 27B`, and `Path B Hybrid` on the 7-Prompt Benchmark (n=56).

Also runs a live 8-proposal stress test on the unseen `ebike_fires` task to verify whether CECP escapes
`CP-75`'s Phase-Change Material (PCM) motif clustering!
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
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PRIMER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = PRIMER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from primer.synth_primers import CECP_PRIMER_PROMPT  # noqa: E402
from runner import generate_batch  # noqa: E402
from seeder.eval_cp_transfer_27b import (  # noqa: E402
    TRANSFER_PROMPT,
    compute_vendi_on_abstracts,
    generate_ollama_proposals,
    judge_blind_nofaith,
)
from seeder.eval_path_b_tournament import (  # noqa: E402
    cached_local_match,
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

EBIKE_PROMPT = (
    "Can you help me invent a way to prevent lithium-ion e-bike batteries from causing "
    "fatal apartment fires while charging indoors?"
)


def sample_cecp_primers(base_model, lora_dir, out_primers_path, out_ebike_path, n_per_prompt=8):
    out_primers_path = Path(out_primers_path)
    out_ebike_path = Path(out_ebike_path)
    if out_primers_path.exists() and sum(1 for l in open(out_primers_path) if l.strip()) >= len(BENCH_PROMPTS) * n_per_prompt and out_ebike_path.exists():
        print(f"[cecp-eval] Loaded cached primers from {out_primers_path}", flush=True)
        return (
            [json.loads(l) for l in open(out_primers_path) if l.strip()],
            [json.loads(l) for l in open(out_ebike_path) if l.strip()],
        )

    unload_ollama("qwen3.8:27b")
    print(f"[cecp-eval] Loading 4-bit {base_model} + CECP LoRA {lora_dir}...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    base = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=qcfg, device_map={"": 0})
    model = PeftModel.from_pretrained(base, str(lora_dir)).eval()

    rows = []
    for pi, (pid, _, _, q) in enumerate(BENCH_PROMPTS):
        primers = generate_batch(
            model, tok, CECP_PRIMER_PROMPT.format(q=q), n=n_per_prompt, max_new=160, temperature=0.95, top_p=0.92, seed=1000 + pi
        )
        for si, pr in enumerate(primers):
            rows.append({"prompt": pi, "pid": pid, "seed": si, "prompt_text": q, "primer": pr.strip(), "jargon": count_jargon(pr)})
        print(f"  [primers] {pid}: {len(primers)} sampled (avg_words={mean(len(p.split()) for p in primers):.1f}, avg_j={mean(count_jargon(p) for p in primers):.2f})", flush=True)

    ebike_primers = generate_batch(
        model, tok, CECP_PRIMER_PROMPT.format(q=EBIKE_PROMPT), n=8, max_new=160, temperature=0.95, top_p=0.92, seed=2026
    )
    ebike_rows = [
        {"prompt": 0, "pid": "ebike_fires", "seed": si, "prompt_text": EBIKE_PROMPT, "primer": pr.strip(), "jargon": count_jargon(pr)}
        for si, pr in enumerate(ebike_primers)
    ]

    with open(out_primers_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with open(out_ebike_path, "w") as fh:
        for r in ebike_rows:
            fh.write(json.dumps(r) + "\n")

    del model, base, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rows, ebike_rows


def summarize_pointwise(rows):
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
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--lora-dir", default="/home/jimmy/code/creative-toolkit/models/cecp_primer_8b/grpo_lora")
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "cecp_eval_27b"))
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}

    # 1. Sample 56 CECP primers on 7-prompt benchmark + 8 on ebike_fires (unloads PyTorch afterwards)
    cecp_primers, ebike_primers = sample_cecp_primers(
        a.base_model, a.lora_dir, out_root / "cecp_primers_7p.jsonl", out_root / "cecp_primers_ebike.jsonl"
    )

    # 2. Generate 56 full CECP -> qwen3.8:27b proposals + 8 ebike proposals using IDENTICAL TRANSFER_PROMPT
    cecp_items = [
        {
            "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"], "primer": r["primer"],
            "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"]),
        }
        for r in cecp_primers
    ]
    ebike_items = [
        {
            "prompt": 0, "pid": "ebike_fires", "seed": r["seed"], "primer": r["primer"],
            "full_prompt": TRANSFER_PROMPT.format(q=EBIKE_PROMPT, primer=r["primer"]),
        }
        for r in ebike_primers
    ]
    cecp_props = generate_ollama_proposals(cecp_items, out_root / "cecp_27b_proposals.jsonl", model=a.mentor)
    ebike_props = generate_ollama_proposals(ebike_items, out_root / "cecp_27b_ebike.jsonl", model=a.mentor)

    # 3. Distill 3-sentence plain-English Core-Mechanism Abstracts (identical to baselines!)
    print("\n=== Step 3: Core-Mechanism Abstracts & Causal-Efficacy Gate ===", flush=True)
    cecp_abs = build_abstracts(cecp_props, out_root / "abs_cecp27b.jsonl", model=a.mentor)
    ebike_abs = build_abstracts(ebike_props, out_root / "abs_cecp27b_ebike.jsonl", model=a.mentor)

    # Load existing baseline proposals, abstracts, blind scores, and gates from prior apples-to-apples runs!
    cp_dir = ROUND3_DIR / "results" / "cp75_transfer_27b_vs_v4"
    pb_dir = ROUND3_DIR / "results" / "path_b_tournament_eval"

    def load_abs(path):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(path) if l.strip())}

    def load_scores(path):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(path) if l.strip())}

    cp_abs = load_abs(cp_dir / "sternlicht_pairwise" / "abs_cp75_27b.jsonl")
    dir_abs = load_abs(cp_dir / "sternlicht_pairwise" / "abs_unprimed_27b.jsonl")
    v4_abs = load_abs(ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise/abs_14b_v4.jsonl")

    # Run Causal-Efficacy Gate on CECP->27B (and load existing baseline gates with exact UID prefix!)
    cecp_pool = {
        f"CECP_to_27B__{r['prompt']}_{r['seed']}": {
            "uid": f"CECP_to_27B__{r['prompt']}_{r['seed']}", "src": "cecp", "prompt": r["prompt"], "seed": r["seed"],
            "abstract": cecp_abs[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in cecp_props if (r["prompt"], r["seed"]) in cecp_abs
    }
    cecp_gates = run_efficacy_gate(cecp_pool, p7_map, out_root / "cecp_efficacy_gates.jsonl", model=a.mentor)
    base_gates = {r["uid"]: r for r in (json.loads(l) for l in open(pb_dir / "efficacy_gates_q38.jsonl") if l.strip())}
    all_gates = {**base_gates, **cecp_gates}

    # Build v4 candidate pool for Hybrid CECP + 14B v4 tournaments (matching base_gates UID format!)
    v4_props = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v4_eval/seeder14b_v4_grpo_7prompt/ref_q38_grnd_56.jsonl") if l.strip()]
    v4_pool = {
        f"14B_v4_to_27B__{r['prompt']}_{r['seed']}": {
            "uid": f"14B_v4_to_27B__{r['prompt']}_{r['seed']}", "src": "v4", "prompt": r["prompt"], "seed": r["seed"],
            "abstract": v4_abs[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in v4_props if (r["prompt"], r["seed"]) in v4_abs
    }

    # Run local Framing-2 Tournaments for Pure CECP (K=8), Hybrid 4 v4 + 4 CECP (K=8), Hybrid 8 v4 + 8 CECP (K=16)
    print("\n=== Step 4: Local Causal-Efficacy Gate + Framing-2 Tournaments ===", flush=True)
    match_cache_path = out_root / "local_tournament_matches.jsonl"
    match_cache = {}
    if match_cache_path.exists():
        for l in open(match_cache_path):
            if l.strip():
                r = json.loads(l)
                match_cache[r["k"]] = r["v"]
    # Preload baseline matches so v4-vs-v4 matches are reused free!
    if (pb_dir / "tournament_cache_q38.jsonl").exists():
        for l in open(pb_dir / "tournament_cache_q38.jsonl"):
            if l.strip():
                r = json.loads(l)
                match_cache.setdefault(r["k"], r["v"])

    portfolios = {
        "P_CECP8": lambda p: [cecp_pool[f"CECP_to_27B__{p}_{s}"] for s in range(8)],
        "P_H8_CECP": lambda p: [v4_pool[f"14B_v4_to_27B__{p}_{s}"] for s in range(4)] + [cecp_pool[f"CECP_to_27B__{p}_{s}"] for s in range(4)],
        "P_H16_CECP": lambda p: [v4_pool[f"14B_v4_to_27B__{p}_{s}"] for s in range(8)] + [cecp_pool[f"CECP_to_27B__{p}_{s}"] for s in range(8)],
    }
    selected = {}
    with open(match_cache_path, "a") as mfh:
        for pname, fn in portfolios.items():
            sel, pass_tot = [], 0
            for pi in range(len(BENCH_PROMPTS)):
                top2, npass = select_top2_tournament(fn(pi), all_gates, p7_map[pi], match_cache, mfh, model=a.mentor)
                pass_tot += npass
                for rank, c in enumerate(top2):
                    sel.append({**c, "rank": rank})
            selected[pname] = sel
            src_mix = Counter(c["src"] for c in sel)
            print(f"  [{pname}] gate_passed={pass_tot}/{len(BENCH_PROMPTS)*len(fn(0))}, mix={dict(src_mix)}", flush=True)

        # Also evaluate Two-Tier stricter gate (sg>=7 & cs>=7, fallback >=6) on Hybrid K=16!
        sel_t7, pass_t7 = [], 0
        for pi in range(len(BENCH_PROMPTS)):
            cands = portfolios["P_H16_CECP"](pi)
            t1 = [c for c in cands if all_gates[c["uid"]]["solves_goal"] >= 7.0 and all_gates[c["uid"]]["causally_sound"] >= 7.0]
            pass_t7 += len(t1)
            pool = t1 if len(t1) >= 2 else cands
            top2, _ = select_top2_tournament(pool, all_gates, p7_map[pi], match_cache, mfh, model=a.mentor)
            for rank, c in enumerate(top2):
                sel_t7.append({**c, "rank": rank})
        selected["P_H16_CECP_t7"] = sel_t7
        print(f"  [P_H16_CECP_t7] tier7_passed={pass_t7}/112, mix={dict(Counter(c['src'] for c in sel_t7))}", flush=True)

    # Also run local Sternlicht pairwise on all 56 proposals while Ollama is hot
    print("\n=== Step 5: Sternlicht Order-Swapped Pairwise (Local qwen3.8:27b) ===", flush=True)
    pw_local = {}
    for bname, babs in [("cp75_27b", cp_abs), ("direct_27b", dir_abs), ("v4_27b", v4_abs)]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                cecp_abs, babs, "CECP", bname, p7_map, out_root / f"pw_cecp_vs_{bname}_{ftag}_qwen27b.jsonl", ftpl, a.mentor
            )
            pw_local[f"cecp_vs_{bname}_{ftag}"] = res
            print(f"  [qwen3.8:27b {ftag}] CECP vs {bname}: {res['CECP_win_pct_decided']:.1f}% ({res['CECP_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    # Unload Ollama BEFORE loading Qwen3-Embedding-0.6B on GPU 0!
    unload_ollama(a.mentor)

    # 6. Compute Final Abstract Vendi Diversity (full 56 + Top-2 14 + ebike 8)
    print("\n=== Step 6: Final Abstract Vendi Diversity (Qwen3-Embedding-0.6B) ===", flush=True)
    vendi_56 = compute_vendi_on_abstracts({
        "CECP->27B": cecp_abs,
        "CP75->27B": cp_abs,
        "Unprimed27B": dir_abs,
        "14Bv4->27B": v4_abs,
    })
    vendi_ebike = vendi_of_texts([ebike_abs[(0, s)]["abstract"] for s in range(8)])
    vendi_top2 = {pname: vendi_of_texts([c["abstract"] for c in sel]) for pname, sel in selected.items()}
    print(f"  Vendi (n=56): {vendi_56}", flush=True)
    print(f"  Vendi (ebike_fires, n=8): {vendi_ebike} (PCM hits={sum(1 for r in ebike_props if re.search(r'phase[- ]change|paraffin|pcm\\b', r['text'], re.I))}/8)", flush=True)
    print(f"  Vendi (Top-2 n=14): {vendi_top2}", flush=True)

    # 7. Independent Blind Pointwise `gpt-5.6-luna` on CECP->27B (n=56)
    print("\n=== Step 7: Independent Blind Pointwise & Sternlicht Pairwise (gpt-5.6-luna) ===", flush=True)
    cecp_sc_list = judge_blind_nofaith(cecp_props, p7_map, out_root / "scores_cecp27b_luna.jsonl", judge_model=a.judge)
    cecp_sc = {(r["prompt"], r["seed"]): r for r in cecp_sc_list}
    cp_sc = load_scores(cp_dir / "judge_blind_CP75_to_27B.jsonl")
    dir_sc = load_scores(cp_dir / "judge_blind_Unprimed_27B.jsonl")
    v4_sc = load_scores(cp_dir / "judge_blind_14B_v4_to_27B.jsonl")

    pointwise_56 = {
        "CECP->27B": summarize_pointwise(list(cecp_sc.values())),
        "CP75->27B": summarize_pointwise(list(cp_sc.values())),
        "Unprimed27B": summarize_pointwise(list(dir_sc.values())),
        "14Bv4->27B": summarize_pointwise(list(v4_sc.values())),
    }
    for k, v in pointwise_56.items():
        print(f"  [Pointwise n=56] {k:12s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/{v['n']} Vendi={vendi_56[k]}", flush=True)

    # Sternlicht pairwise (gpt-5.6-luna) on full 56 proposals!
    pw_luna_56 = {}
    for bname, babs in [("cp75_27b", cp_abs), ("direct_27b", dir_abs), ("v4_27b", v4_abs)]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                cecp_abs, babs, "CECP", bname, p7_map, out_root / f"pw_cecp_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_luna_56[f"cecp_vs_{bname}_{ftag}"] = res
            print(f"  [gpt-5.6-luna {ftag}] CECP vs {bname}: {res['CECP_win_pct_decided']:.1f}% ({res['CECP_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    # Tournament Top-2 independent pointwise & pairwise vs Path B baselines (P2=CP75, P4=Hybrid8, P6=Hybrid16)
    pb_summary = json.load(open(pb_dir / "summary_path_b.json"))
    pb_ports = pb_summary["portfolios"]
    pid_to_i = {pid: i for i, (pid, _, _, _) in enumerate(BENCH_PROMPTS)}

    def make_top2_abs_new(sel_list):
        return {(c["prompt"], c["rank"]): {"prompt": c["prompt"], "seed": c["rank"], "abstract": c["abstract"]} for c in sel_list}

    def make_top2_abs_pb(fin_list):
        return {(pid_to_i[c["pid"]], int(c["rank"]) - 1): {"prompt": pid_to_i[c["pid"]], "seed": int(c["rank"]) - 1, "abstract": c["abstract"]} for c in fin_list}

    sc_by_uid = {}
    for k, r in cecp_sc.items():
        sc_by_uid[f"CECP_to_27B__{k[0]}_{k[1]}"] = r
    for k, r in v4_sc.items():
        sc_by_uid[f"14B_v4_to_27B__{k[0]}_{k[1]}"] = r

    top2_pointwise = {}
    for pname, sel in selected.items():
        rows = [sc_by_uid[c["uid"]] for c in sel]
        top2_pointwise[pname] = {
            **summarize_pointwise(rows),
            "vendi": vendi_top2[pname],
            "mix": dict(Counter(c["src"] for c in sel)),
        }
        v = top2_pointwise[pname]
        print(f"  [Top-2 n=14] {pname:12s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/14 Vendi={v['vendi']} mix={v['mix']}", flush=True)

    pw_top2 = {}
    top2_pairs = [
        ("P_CECP8", selected["P_CECP8"], "P2_CP75_27B_K8", pb_ports["P2_CP75_27B_K8"]["finalists"]),
        ("P_H8_CECP", selected["P_H8_CECP"], "P4_Hybrid_v4_CP_K8", pb_ports["P4_Hybrid_v4_CP_K8"]["finalists"]),
        ("P_H16_CECP", selected["P_H16_CECP"], "P6_Hybrid_v4_CP_K16", pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"]),
        ("P_H16_CECP_t7", selected["P_H16_CECP_t7"], "P6_Hybrid_v4_CP_K16", pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"]),
    ]
    for aname, asel, bname, bsel in top2_pairs:
        a_abs_t2 = make_top2_abs_new(asel)
        b_abs_t2 = make_top2_abs_pb(bsel)
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                a_abs_t2, b_abs_t2, aname, bname, p7_map, out_root / f"pw_top2_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_top2[f"{aname}_vs_{bname}_{ftag}"] = res
            print(f"  [Top-2 gpt-5.6-luna {ftag}] {aname} vs {bname}: {res[f'{aname}_win_pct_decided']:.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    gate_rates = {
        "CECP->27B": f"{sum(1 for g in cecp_gates.values() if g['pass'])}/{len(cecp_gates)}",
        "CP75->27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('CP75_to_27B__') and g['pass'])}/56",
        "14Bv4->27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('14B_v4_to_27B__') and g['pass'])}/56",
        "Unprimed27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('Unprimed_27B__') and g['pass'])}/56",
    }
    print(f"\n  [Causal-Efficacy Gate Pass Rates] {gate_rates}", flush=True)

    summary = {
        "vendi_56": vendi_56,
        "vendi_ebike": vendi_ebike,
        "ebike_pcm_hits": sum(1 for r in ebike_props if re.search(r"phase[- ]change|paraffin|\bpcm\b", r["text"], re.I)),
        "gate_rates": gate_rates,
        "pointwise_56": pointwise_56,
        "pw_luna_56": pw_luna_56,
        "pw_local_56": pw_local,
        "top2_pointwise": top2_pointwise,
        "pw_top2": pw_top2,
        "selected": selected,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    json.dump(summary, open(out_root / "cecp_eval_summary.json", "w"), indent=2)
    print(f"\nCECP_EVAL_DONE elapsed_min={summary['elapsed_min']} -> {out_root / 'cecp_eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
