"""Option A & C Hybrid Test: CECP v1 Creative Primer -> Router-Masked vs. Unmasked Qwen4-35B-A3B.

Tests across BOTH `dental` (n=18) and `neuroevolution` (n=18) = 36 proposals per arm:
  1. qwen4_direct             : Unprimed DIRECT_PROMPT -> unmodified Qwen4-35B-A3B
  2. cecp_qwen4_unmasked      : CECP v1 primer (TRANSFER_PROMPT) -> unmodified Qwen4-35B-A3B  [Option C]
  3. cecp_qwen4_mask48        : CECP v1 primer -> Qwen4-35B-A3B with top-48 SOL experts masked [Option A]
  4. cecp_qwen4_mask32_boost08: CECP v1 primer -> Qwen4-35B-A3B with top-32 SOL masked + top-16 ortho +0.8 [Option A+]

Evaluated blindly on `gpt-5.6-luna`:
  - Pointwise N, U, F, Parsimony, Hit(N>=7, U>=6), N>=8, Duds(N<=3)
  - Order-swapped Sternlicht pairwise (Framing 1: Paradigm Shift; Framing 2: Clever + Workable)
  - Dogma rate, jargon density, refusal/bad rate, and Qwen3-Embedding-0.6B Vendi diversity.
"""
import argparse
import gc
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
ROOT_DIR = ROUND3_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import TOPICS, ask_llm, dogma_rate  # noqa: E402
from moe_novice.probe_moe_routing import GEN_TEXTS, ORTHO_TEXTS, PROB_TEXTS as DENTAL_PROB, SOL_TEXTS as DENTAL_SOL  # noqa: E402
from moe_novice.probe_qwen4_moe import Qwen4MoeClient, build_bias_matrix, compute_vendi_all  # noqa: E402
from moe_novice.test_multilens_general import NEURO_PROB_TEXTS, NEURO_SOL_TEXTS  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from primer.synth_primers import CECP_PRIMER_PROMPT  # noqa: E402
from runner import generate_batch  # noqa: E402
from seeder.eval_cp_transfer_27b import DIRECT_PROMPT, TRANSFER_PROMPT, judge_blind_nofaith  # noqa: E402
from seeder.eval_seeder_v4 import PAIRWISE_FRAMING_1, PAIRWISE_FRAMING_2  # noqa: E402
from seeder.seeder_service import count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402


def build_prompt_table():
    rows = []
    idx = 0
    for topic in ("dental", "neuroevolution"):
        for ti, q in enumerate(TOPICS[topic]["prompts"]):
            rows.append({"prompt": idx, "topic": topic, "topic_idx": ti, "q": q})
            idx += 1
    return rows


def sample_primers(prompt_table, out_path, n_per_prompt=6):
    out_path = Path(out_path)
    if out_path.exists():
        cached = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
        if len(cached) >= len(prompt_table) * n_per_prompt:
            print(f"[step1] Loaded {len(cached)} cached CECP v1 primers from {out_path}", flush=True)
            return cached

    unload_ollama("qwen3.8:27b")
    base_model = "Qwen/Qwen3-8B"
    lora_dir = ROOT_DIR / "models" / "cecp_primer_8b" / "grpo_lora"
    print(f"[step1] Loading 4-bit {base_model} + CECP v1 LoRA ({lora_dir})...", flush=True)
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
    for pinfo in prompt_table:
        pi, topic, q = pinfo["prompt"], pinfo["topic"], pinfo["q"]
        primers = generate_batch(
            model, tok, CECP_PRIMER_PROMPT.format(q=q),
            n=n_per_prompt, max_new=160, temperature=0.95, top_p=0.92, seed=3000 + pi,
        )
        for si, pr in enumerate(primers):
            rows.append({
                "prompt": pi, "topic": topic, "topic_idx": pinfo["topic_idx"],
                "seed": si, "q": q, "primer": pr.strip(),
            })
        print(f"  [primers] p{pi} ({topic}): {len(primers)} sampled (avg_words={mean(len(p.split()) for p in primers):.1f})", flush=True)

    with open(out_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    del model, base, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def run_pairwise_gpt(a_rows, b_rows, prompt_map, framing_tmpl, out_path, judge="gpt-5.6-luna"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    a_map = {(r["prompt"], r["seed"]): r for r in a_rows}
    b_map = {(r["prompt"], r["seed"]): r for r in b_rows}
    keys = sorted(a_map.keys())
    todo = [k for k in keys if k not in done]

    def ask_one(req, pa, pb):
        raw = ask_llm(judge, framing_tmpl.format(request=req, prop_a=pa[:8000], prop_b=pb[:8000]), json_mode=True)
        if not raw:
            return "tie"
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)).get("winner", "tie") if m else "tie"

    def eval_key(k):
        req = prompt_map[k[0]]["q"]
        w1 = ask_one(req, a_map[k]["text"], b_map[k]["text"])  # A=a, B=b
        w2 = ask_one(req, b_map[k]["text"], a_map[k]["text"])  # A=b, B=a
        if w1 == "A" and w2 == "B":
            verdict = "A"
        elif w1 == "B" and w2 == "A":
            verdict = "B"
        else:
            verdict = "tie"
        return {"prompt": k[0], "seed": k[1], "topic": prompt_map[k[0]]["topic"], "w1": w1, "w2": w2, "verdict": verdict}

    if todo:
        with ThreadPoolExecutor(8) as ex:
            new_rows = list(ex.map(eval_key, todo))
        with open(out_path, "a") as fh:
            for r in new_rows:
                fh.write(json.dumps(r) + "\n")
                done[(r["prompt"], r["seed"])] = r

    all_rows = [done[k] for k in keys if k in done]
    def tally(sub):
        aw = sum(1 for r in sub if r["verdict"] == "A")
        bw = sum(1 for r in sub if r["verdict"] == "B")
        ti = sum(1 for r in sub if r["verdict"] == "tie")
        dec = aw + bw
        return {"A_wins": aw, "B_wins": bw, "ties": ti, "A_win_pct": round(100.0 * aw / max(1, dec), 1)}

    return {
        "all": tally(all_rows),
        "dental": tally([r for r in all_rows if r["topic"] == "dental"]),
        "neuroevolution": tally([r for r in all_rows if r["topic"] == "neuroevolution"]),
    }


def summarize_scores_by_topic(score_rows, prompt_map):
    def agg(sub):
        if not sub:
            return {}
        n_vals = [r["novelty"] for r in sub]
        return {
            "n": len(sub),
            "N": round(mean(n_vals), 2),
            "U": round(mean(r["utility"] for r in sub), 2),
            "F": round(mean(r["feasibility"] for r in sub), 2),
            "P": round(mean(r["parsimony"] for r in sub), 2),
            "jargon": round(mean(r["jargon"] for r in sub), 2),
            "hit_pct": round(100.0 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in sub), 1),
            "n_ge_8": sum(1 for r in sub if r["novelty"] >= 8),
            "duds": sum(1 for r in sub if r["novelty"] <= 3),
        }
    return {
        "all": agg(score_rows),
        "dental": agg([r for r in score_rows if prompt_map[r["prompt"]]["topic"] == "dental"]),
        "neuroevolution": agg([r for r in score_rows if prompt_map[r["prompt"]]["topic"] == "neuroevolution"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-prompt", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=750)
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "qwen4_option_a_hybrid"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    prompt_table = build_prompt_table()
    prompt_map = {r["prompt"]: r for r in prompt_table}
    prompts_by_i = {r["prompt"]: r["q"] for r in prompt_table}

    # Step 1: Sample CECP v1 primers
    primers = sample_primers(prompt_table, out_dir / "cecp_primers.jsonl", n_per_prompt=a.n_per_prompt)

    # Step 2: Generate all 4 arms with Qwen4-35B-A3B via qwen4_moe_tool
    arms = ["qwen4_direct", "cecp_qwen4_unmasked", "cecp_qwen4_mask48", "cecp_qwen4_mask32_boost08"]
    need_gen = [arm for arm in arms if not (out_dir / f"props_{arm}.jsonl").exists() or sum(1 for l in open(out_dir / f"props_{arm}.jsonl") if l.strip()) < len(primers)]

    if need_gen:
        print(f"\n[step2] Launching qwen4_moe_tool for arms: {need_gen}...", flush=True)
        cli = Qwen4MoeClient(MOE_DIR / "qwen4_moe_tool", n_ctx=3072)
        layers = list(range(4, cli.n_layer))
        eps = 1e-4
        try:
            p_gen = cli.profile(GEN_TEXTS)
            p_ortho = cli.profile(ORTHO_TEXTS)
            p_d_sol = cli.profile(DENTAL_SOL)
            p_d_prob = cli.profile(DENTAL_PROB)
            p_n_sol = cli.profile(NEURO_SOL_TEXTS)
            p_n_prob = cli.profile(NEURO_PROB_TEXTS)

            def make_ranks(p_sol, p_prob):
                sol_spec = p_sol / (p_gen + 3.0 * p_prob + eps)
                ortho_spec = p_ortho / (p_gen + p_sol + eps)
                return (
                    [np.argsort(-sol_spec[li]).tolist() for li in range(cli.n_layer)],
                    [np.argsort(-ortho_spec[li]).tolist() for li in range(cli.n_layer)],
                )

            ranks = {
                "dental": make_ranks(p_d_sol, p_d_prob),
                "neuroevolution": make_ranks(p_n_sol, p_n_prob),
            }
            bias_by_arm_topic = {}
            for topic in ("dental", "neuroevolution"):
                sr, orr = ranks[topic]
                bias_by_arm_topic[("cecp_qwen4_mask48", topic)] = build_bias_matrix(
                    cli.n_layer, cli.n_expert, layers, mask_ranks=sr, mask_m=48
                )
                bias_by_arm_topic[("cecp_qwen4_mask32_boost08", topic)] = build_bias_matrix(
                    cli.n_layer, cli.n_expert, layers, mask_ranks=sr, mask_m=32, boost_ranks=orr, boost_k=16, boost_beta=0.8
                )

            for arm in need_gen:
                t1 = time.time()
                out_p = out_dir / f"props_{arm}.jsonl"
                rows = []
                cur_topic = None
                if arm in ("qwen4_direct", "cecp_qwen4_unmasked"):
                    cli.clear_bias()
                for item in primers:
                    topic = item["topic"]
                    if arm not in ("qwen4_direct", "cecp_qwen4_unmasked") and topic != cur_topic:
                        cli.set_bias(bias_by_arm_topic[(arm, topic)], shared_scale=1.0, shared_min_layer=4)
                        cur_topic = topic
                    if arm == "qwen4_direct":
                        full_p = DIRECT_PROMPT.format(q=item["q"])
                    else:
                        full_p = TRANSFER_PROMPT.format(q=item["q"], primer=item["primer"])
                    res = cli.generate(full_p, max_tokens=a.max_tokens, temp=0.8, top_p=0.95, seed=4000 + item["prompt"] * 100 + item["seed"])
                    txt = res["text"].strip()
                    rows.append({
                        "prompt": item["prompt"],
                        "topic": topic,
                        "seed": item["seed"],
                        "primer": "" if arm == "qwen4_direct" else item["primer"],
                        "text": txt,
                        "jargon": count_jargon(txt),
                        "n_tokens": res["n_tokens"],
                    })
                with open(out_p, "w") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
                bad = sum(1 for r in rows if is_bad_seed(r["text"]) or len(r["text"].split()) < 40)
                dr_d = dogma_rate([r for r in rows if r["topic"] == "dental"], "dental")
                dr_n = dogma_rate([r for r in rows if r["topic"] == "neuroevolution"], "neuroevolution")
                print(
                    f"  [{arm:26s}] 36 props in {time.time()-t1:.1f}s | bad={bad}/36 | "
                    f"dental core_dogma={dr_d['core_rate']*100:.0f}% | neuro core_dogma={dr_n['core_rate']*100:.0f}% | "
                    f"jargon={mean(r['jargon'] for r in rows):.2f}",
                    flush=True,
                )
        finally:
            cli.close()

    # Load all generated proposals
    props_by_arm = {
        arm: [json.loads(l) for l in (out_dir / f"props_{arm}.jsonl").read_text().splitlines() if l.strip()]
        for arm in arms
    }

    # Step 3: Vendi diversity (VRAM free!)
    print("\n[step3] Computing Qwen3-Embedding-0.6B Vendi Diversity...", flush=True)
    vendi_in = {}
    for arm, rows in props_by_arm.items():
        vendi_in[f"{arm}__all"] = [r["text"] for r in rows]
        vendi_in[f"{arm}__dental"] = [r["text"] for r in rows if r["topic"] == "dental"]
        vendi_in[f"{arm}__neuro"] = [r["text"] for r in rows if r["topic"] == "neuroevolution"]
    vendis = compute_vendi_all(vendi_in)

    # Step 4: Blind gpt-5.6-luna Pointwise + Order-Swapped Pairwise (F1 & F2)
    print("\n[step4] Running Blind gpt-5.6-luna Pointwise + Sternlicht Pairwise (F1 & F2)...", flush=True)
    summary = {"pointwise": {}, "dogma": {}, "vendi": {}, "pairwise": {}}
    for arm in arms:
        rows = props_by_arm[arm]
        sc = judge_blind_nofaith(rows, prompts_by_i, out_dir / f"scores_{arm}_luna.jsonl", judge_model="gpt-5.6-luna")
        s_tab = summarize_scores_by_topic(sc, prompt_map)
        summary["pointwise"][arm] = s_tab
        summary["dogma"][arm] = {
            "dental": dogma_rate([r for r in rows if r["topic"] == "dental"], "dental"),
            "neuroevolution": dogma_rate([r for r in rows if r["topic"] == "neuroevolution"], "neuroevolution"),
        }
        summary["vendi"][arm] = {
            "all": vendis[f"{arm}__all"],
            "dental": vendis[f"{arm}__dental"],
            "neuroevolution": vendis[f"{arm}__neuro"],
        }
        a_all = s_tab["all"]
        a_d = s_tab["dental"]
        a_n = s_tab["neuroevolution"]
        print(
            f"  [{arm:26s}] ALL: N={a_all['N']:.2f} U={a_all['U']:.2f} F={a_all['F']:.2f} P={a_all['P']:.2f} "
            f"hit={a_all['hit_pct']:4.1f}% N>=8={a_all['n_ge_8']:2d}/36 duds={a_all['duds']} Vendi={vendis[f'{arm}__all']:.2f} | "
            f"DEN(N={a_d['N']:.2f},hit={a_d['hit_pct']:.0f}%,N>=8={a_d['n_ge_8']}) "
            f"NEU(N={a_n['N']:.2f},hit={a_n['hit_pct']:.0f}%,N>=8={a_n['n_ge_8']})",
            flush=True,
        )

    pairs = [
        ("cecp_qwen4_unmasked", "qwen4_direct"),
        ("cecp_qwen4_mask48", "cecp_qwen4_unmasked"),
        ("cecp_qwen4_mask32_boost08", "cecp_qwen4_unmasked"),
        ("cecp_qwen4_mask48", "qwen4_direct"),
        ("cecp_qwen4_mask32_boost08", "qwen4_direct"),
    ]
    for arm_a, arm_b in pairs:
        for fname, ftmpl in (("F1_paradigm", PAIRWISE_FRAMING_1), ("F2_clever", PAIRWISE_FRAMING_2)):
            key = f"{arm_a}__vs__{arm_b}__{fname}"
            pw = run_pairwise_gpt(
                props_by_arm[arm_a], props_by_arm[arm_b], prompt_map, ftmpl,
                out_dir / f"pw_{key}.jsonl", judge="gpt-5.6-luna",
            )
            summary["pairwise"][key] = pw
            print(
                f"  PW [{fname:11s}] {arm_a} vs {arm_b}: "
                f"ALL {pw['all']['A_wins']}-{pw['all']['B_wins']}-{pw['all']['ties']} ({pw['all']['A_win_pct']}%) | "
                f"DEN {pw['dental']['A_wins']}-{pw['dental']['B_wins']} | "
                f"NEU {pw['neuroevolution']['A_wins']}-{pw['neuroevolution']['B_wins']}",
                flush=True,
            )

    json.dump(summary, open(out_dir / "summary_option_a.json", "w"), indent=2)
    print(f"\nOPTION_A_DONE total_min={(time.time()-t0)/60:.2f} -> {out_dir / 'summary_option_a.json'}", flush=True)


if __name__ == "__main__":
    main()
