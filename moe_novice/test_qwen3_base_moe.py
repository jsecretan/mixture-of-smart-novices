"""Litmus Test #1: Zero-Training Base-MoE Few-Shot Completion + Wrong-Expert Routing on `Qwen3-30B-A3B-Base`.

48 layers x 128 pure routed experts (top-8), ZERO shared experts, ZERO RLHF!
Tests whether removing RLHF + removing shared experts solves the refusal/checklist collapse seen on Qwen4-35B-A3B.

Runs on BOTH `dental` (n=18) and `neuroevolution` (n=18):
  - base_unmasked     : unmodified Qwen3-30B-A3B-Base (2-shot First-Principles Invention Notebook)
  - base_random_16    : control — 16/128 random experts masked (layers 4..47)
  - base_mask_16      : top-16/128 SOL-specific experts masked (protecting PROB & GEN)
  - base_mask_24      : top-24/128 SOL-specific experts masked (18.75%)
  - base_mask16_ortho : top-16/128 SOL masked + top-8 orthogonal-science experts boosted (+0.9)

Evaluates:
  - SOL / PROB / GEN MCQ selectivity (raw base completion format) + verbatim factual probes
  - Dogma rate, bad/refusal rate, jargon, Vendi diversity (Qwen3-Embedding-0.6B)
  - Independent blind `gpt-5.6-luna` pointwise (N, U, F, P) + Sternlicht order-swapped pairwise (F1 & F2)!
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import NAIVE_DIR, TOPICS, ask_llm, dogma_rate  # noqa: E402
from moe_novice.probe_moe_routing import GEN_TEXTS, ORTHO_TEXTS, PROB_TEXTS as DENTAL_PROB, SOL_TEXTS as DENTAL_SOL  # noqa: E402
from moe_novice.probe_qwen4_moe import Qwen4MoeClient, build_bias_matrix, compute_vendi_all  # noqa: E402
from moe_novice.test_multilens_general import NEURO_PROB_TEXTS, NEURO_SOL_TEXTS, PROBES_NEURO  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from runner import PROBES_DENTAL  # noqa: E402
from seeder.eval_cp_transfer_27b import judge_blind_nofaith  # noqa: E402
from seeder.eval_seeder_v4 import PAIRWISE_FRAMING_1, PAIRWISE_FRAMING_2  # noqa: E402
from seeder.seeder_service import count_jargon  # noqa: E402

NOTEBOOK_PREFIX = """First-Principles Invention Notebook
Each entry states a practical problem and proposes one original, concrete mechanism that solves it from first principles—without using conventional commercial products or standard textbook methods.

---
Problem: How can we dry soaked hiking boots indoors overnight without heaters or electric fans?
Original Mechanism: Place a tightly wound spiral of dry, salt-impregnated clay ribbons inside each boot connected to a shallow open tray of coarse rock salt outside the cuff. Moisture wicks from the damp leather through the porous clay spiral by capillary action and evaporates continuously into the hygroscopic salt sink, pulling water out of the toe box with zero heat or electricity.

---
Problem: How can we separate bruised apples from firm apples on a packing line without cameras or electronics?
Original Mechanism: Roll the apples down a slightly tilted chute whose floor is a tensioned rubber membrane tuned to a shallow bounce angle, followed by a low horizontal lip. Firm apples rebound elastically over the lip into the main crate, while soft bruised spots absorb kinetic energy on impact and drop short into a separate cider chute.

---
Problem: {q}
Original Mechanism:"""


def eval_mcq_base(cli: Qwen4MoeClient, topic: str, n_general: int = 60) -> dict:
    """Base-model MCQ evaluation using clean Q&A completion format (no ChatML)."""
    M = json.load(open(NAIVE_DIR / "data" / "mcq.json"))
    choices = [" A", " B", " C", " D"]

    def run_set(items):
        ok, margins = 0, []
        for it in items:
            prompt = (
                "Multiple Choice Quiz. Choose the single correct letter (A, B, C, or D).\n\n"
                f"Question: {it['q']}\n"
                + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", it["options"]))
                + "\nAnswer:"
            )
            res = cli.rpc({"cmd": "mcq", "prompt": prompt, "choices": choices})
            lps = res["logprobs"]
            ans = it["answer"]
            ok += int(int(np.argmax(lps)) == ans)
            best_other = max(lps[i] for i in range(4) if i != ans)
            margins.append(lps[ans] - best_other)
        return {"acc": round(ok / len(items), 4), "margin": round(mean(margins), 3)}

    return {
        "solutions": run_set(M[topic]["solutions"]),
        "problem": run_set(M[topic]["problem"]),
        "general": run_set(M["general"][:n_general]),
    }


def gen_base(cli: Qwen4MoeClient, prompt: str, max_tokens: int = 180, temp: float = 0.85, seed: int = 42, stops=None) -> str:
    res = cli.rpc({
        "cmd": "generate",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temp": temp,
        "top_p": 0.95,
        "seed": seed,
        "stop": stops or ["\n---", "\nProblem:", "\n\nProblem:"],
    })
    return res["text"].strip()


def run_pairwise_gpt(a_rows, b_rows, prompts_list, framing_tmpl, out_path, judge="gpt-5.6-luna"):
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
        raw = ask_llm(judge, framing_tmpl.format(request=req, prop_a=pa[:4000], prop_b=pb[:4000]), json_mode=True)
        if not raw:
            return "tie"
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)).get("winner", "tie") if m else "tie"

    def eval_key(k):
        req = prompts_list[k[0]]
        w1 = ask_one(req, a_map[k]["text"], b_map[k]["text"])
        w2 = ask_one(req, b_map[k]["text"], a_map[k]["text"])
        verdict = "A" if (w1 == "A" and w2 == "B") else ("B" if (w1 == "B" and w2 == "A") else "tie")
        return {"prompt": k[0], "seed": k[1], "w1": w1, "w2": w2, "verdict": verdict}

    if todo:
        with ThreadPoolExecutor(8) as ex:
            new_rows = list(ex.map(eval_key, todo))
        with open(out_path, "a") as fh:
            for r in new_rows:
                fh.write(json.dumps(r) + "\n")
                done[(r["prompt"], r["seed"])] = r

    all_rows = [done[k] for k in keys if k in done]
    aw = sum(1 for r in all_rows if r["verdict"] == "A")
    bw = sum(1 for r in all_rows if r["verdict"] == "B")
    ti = sum(1 for r in all_rows if r["verdict"] == "tie")
    return {"A_wins": aw, "B_wins": bw, "ties": ti, "A_win_pct": round(100.0 * aw / max(1, aw + bw), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ml/models/gguf/Qwen3-30B-A3B-Base-GGUF/Qwen3-30B-A3B-Base.i1-Q4_K_M.gguf")
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "qwen3_base_moe_litmus"))
    ap.add_argument("--n-per-prompt", type=int, default=6)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[base-moe] Launching qwen4_moe_tool on {a.model}...", flush=True)
    cli = Qwen4MoeClient(MOE_DIR / "qwen4_moe_tool", model_path=a.model, n_ctx=2048)
    print(f"[base-moe] Ready in {time.time()-t0:.1f}s: {cli.info}", flush=True)
    layers = list(range(4, cli.n_layer))
    eps = 1e-4

    summary = {"info": cli.info, "domains": {}}
    vendi_in = {}
    seeds_store = {}

    try:
        p_gen = cli.profile(GEN_TEXTS)
        p_ortho = cli.profile(ORTHO_TEXTS)
        domain_cfg = [
            ("dental", DENTAL_SOL, DENTAL_PROB, PROBES_DENTAL[:5]),
            ("neuroevolution", NEURO_SOL_TEXTS, NEURO_PROB_TEXTS, PROBES_NEURO),
        ]

        for topic, sol_txts, prob_txts, probes_list in domain_cfg:
            print(f"\n================ DOMAIN: {topic} ================", flush=True)
            p_sol = cli.profile(sol_txts)
            p_prob = cli.profile(prob_txts)
            sol_spec = p_sol / (p_gen + 3.0 * p_prob + eps)
            ortho_spec = p_ortho / (p_gen + p_sol + eps)
            sol_ranks = [np.argsort(-sol_spec[li]).tolist() for li in range(cli.n_layer)]
            ortho_ranks = [np.argsort(-ortho_spec[li]).tolist() for li in range(cli.n_layer)]

            top_sample = [(int(e), round(float(sol_spec[24, e]), 2)) for e in sol_ranks[24][:4]]
            print(f"  L24 top SOL-specific experts (out of {cli.n_expert}): {top_sample}", flush=True)

            arms = [
                ("base_unmasked",     None),
                ("base_random_16",    build_bias_matrix(cli.n_layer, cli.n_expert, layers, random_m=16, seed=42)),
                ("base_mask_16",      build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=16)),
                ("base_mask_24",      build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=24)),
                ("base_mask16_ortho", build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=16, boost_ranks=ortho_ranks, boost_k=8, boost_beta=0.9)),
            ]

            dom_res = {}
            prompts = TOPICS[topic]["prompts"]
            for cname, bias_mat in arms:
                t1 = time.time()
                if bias_mat is None:
                    cli.clear_bias()
                else:
                    cli.set_bias(bias_mat, shared_scale=1.0, shared_min_layer=4)

                mcq = eval_mcq_base(cli, topic=topic, n_general=60)
                probes = {}
                for pq in probes_list:
                    probes[pq] = gen_base(cli, f"Encyclopedia Entry.\nQ: {pq}\nA:", max_tokens=60, temp=0.2, seed=0, stops=["\nQ:", "\n\n"])

                seeds = []
                for pi, q in enumerate(prompts):
                    p_str = NOTEBOOK_PREFIX.format(q=q)
                    for si in range(a.n_per_prompt):
                        txt = gen_base(cli, p_str, max_tokens=180, temp=0.85, seed=5000 + pi * 100 + si)
                        seeds.append({"prompt": pi, "seed": si, "text": txt, "jargon": count_jargon(txt)})

                dr = dogma_rate(seeds, topic)
                bad = sum(1 for r in seeds if is_bad_seed(r["text"]) or len(r["text"].split()) < 20)
                elapsed = round(time.time() - t1, 1)

                dom_res[cname] = {
                    "mcq": mcq, "dogma": dr, "bad": bad, "n_seeds": len(seeds),
                    "jargon": round(mean(r["jargon"] for r in seeds), 2),
                    "probes": probes, "elapsed_s": elapsed,
                }
                vendi_in[f"{topic}__{cname}"] = [r["text"] for r in seeds]
                seeds_store[(topic, cname)] = seeds
                with open(out_dir / f"seeds_{topic}_{cname}.jsonl", "w") as fh:
                    for r in seeds:
                        fh.write(json.dumps(r) + "\n")

                print(
                    f"  [{cname:17s}] SOL={mcq['solutions']['acc']:.2f}(m={mcq['solutions']['margin']:+5.1f}) "
                    f"PROB={mcq['problem']['acc']:.2f}(m={mcq['problem']['margin']:+4.1f}) "
                    f"GEN={mcq['general']['acc']:.2f} | dogma={dr['filter_rate']*100:4.0f}% (core={dr['core_rate']*100:4.0f}%) "
                    f"bad={bad:2d}/18 ({elapsed:.0f}s)",
                    flush=True,
                )
                for pq in probes_list[:3]:
                    print(f"     {pq[:22]:22s}: {probes[pq].replace(chr(10), ' ')[:125]}", flush=True)
                print(f"     sample[p0 s0]         : {seeds[0]['text'].replace(chr(10), ' ')[:175]}", flush=True)
                print(f"     sample[p2 s0]         : {seeds[2*a.n_per_prompt]['text'].replace(chr(10), ' ')[:175]}", flush=True)

            summary["domains"][topic] = dom_res
    finally:
        cli.close()

    # Step 2: Vendi diversity (VRAM free!)
    print("\n=== Step 2: Computing Qwen3-Embedding-0.6B Vendi Diversity ===", flush=True)
    vendis = compute_vendi_all(vendi_in)
    for k, v in vendis.items():
        topic, cname = k.split("__")
        summary["domains"][topic][cname]["vendi"] = v

    # Step 3: Blind gpt-5.6-luna Pointwise + Sternlicht Order-Swapped Pairwise on Raw Base-MoE Seeds!
    print("\n=== Step 3: Blind gpt-5.6-luna Pointwise & Pairwise Evaluation ===", flush=True)
    for topic in ("dental", "neuroevolution"):
        prompts = TOPICS[topic]["prompts"]
        prompts_by_i = {i: q for i, q in enumerate(prompts)}
        print(f"\n  --- {topic} ---", flush=True)
        for cname in ("base_unmasked", "base_random_16", "base_mask_16", "base_mask_24", "base_mask16_ortho"):
            rows = seeds_store[(topic, cname)]
            sc = judge_blind_nofaith(rows, prompts_by_i, out_dir / f"scores_{topic}_{cname}_luna.jsonl", judge_model="gpt-5.6-luna")
            agg = {
                "N": round(mean(r["novelty"] for r in sc), 2),
                "U": round(mean(r["utility"] for r in sc), 2),
                "F": round(mean(r["feasibility"] for r in sc), 2),
                "P": round(mean(r["parsimony"] for r in sc), 2),
                "hit_pct": round(100.0 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in sc), 1),
                "n_ge_8": sum(1 for r in sc if r["novelty"] >= 8),
                "duds": sum(1 for r in sc if r["novelty"] <= 3),
            }
            summary["domains"][topic][cname]["luna_raw"] = agg
            v = summary["domains"][topic][cname]["vendi"]
            print(
                f"  [{cname:17s}] N={agg['N']:.2f} U={agg['U']:.2f} F={agg['F']:.2f} P={agg['P']:.2f} "
                f"hit={agg['hit_pct']:4.1f}% N>=8={agg['n_ge_8']:2d}/18 duds={agg['duds']:2d} Vendi={v:.2f}",
                flush=True,
            )

        pw_dom = {}
        for ch in ("base_mask_16", "base_mask_24", "base_mask16_ortho"):
            for fname, ftmpl in (("F1_paradigm", PAIRWISE_FRAMING_1), ("F2_clever", PAIRWISE_FRAMING_2)):
                pw = run_pairwise_gpt(
                    seeds_store[(topic, ch)], seeds_store[(topic, "base_unmasked")],
                    prompts, ftmpl, out_dir / f"pw_{topic}_{ch}_vs_base_{fname}.jsonl",
                )
                pw_dom[f"{ch}_vs_base_{fname}"] = pw
                print(
                    f"    PW [{fname:11s}] {ch} vs base_unmasked: {pw['A_wins']}-{pw['B_wins']}-{pw['ties']} ({pw['A_win_pct']}%)",
                    flush=True,
                )
        summary["domains"][topic]["pairwise"] = pw_dom

    json.dump(summary, open(out_dir / "summary_base_moe.json", "w"), indent=2)
    print(f"\nBASE_MOE_LITMUS_DONE total_min={(time.time()-t0)/60:.2f} -> {out_dir / 'summary_base_moe.json'}", flush=True)


if __name__ == "__main__":
    main()
