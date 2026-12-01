"""Apples-to-Apples Head-to-Head Comparison: Creative Priming (`arXiv:2611.11740`, `cp1/step75`)
vs. First-Principles Seeders (`8B v1`, `14B v3`, `14B v4`) & `Qwen3-4B` Base.

Evaluates on the exact 7-Prompt Multi-Domain Benchmark (n=8/prompt = 56 proposals):
  1. Generates 56 Creative-Priming seeds using the trained `naive-llm/data/cp1/step75` LoRA primer
     on `Qwen/Qwen3-8B` -> frozen `Qwen/Qwen3-8B` responder (`disable_adapter()`) with the verbatim
     `PRIMER` + `RESPOND` templates from `naive-llm/cp_lib.py`.
  2. Computes `Vendi` diversity, `bad` rate, motif reuse, and `seed -> ref` jargon density.
  3. Refines all 56 seeds with the exact same local `qwen3.8:27b` `MENTOR_GROUNDED` prompt and
     judges with `gpt-5.6-luna` (`N, U, F, P, Faith`) + objective mentor physics-correction rate.
  4. Runs Sternlicht et al. (`arXiv:2610.02022`) order-swapped blind pairwise judging on uniform
     3-sentence de-jargonized Core-Mechanism Abstracts:
       `CP-75` vs `14B v3`, `CP-75` vs `14B v4`, `CP-75` vs `8B v1`, and `CP-75` vs `4B Base`
     across BOTH framings (`paradigm shift` & `clever + workable`) and BOTH judges (`gpt-5.6-luna`, `qwen3.8:27b`).
"""
import gc
import json
import sys
import time
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
ROOT = ROUND3_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from naive_service import MENTOR_GROUNDED, is_bad_seed  # noqa: E402
from runner import format_chat, generate_batch  # noqa: E402
from seeder.eval_seeder import mentor_local_ollama  # noqa: E402
from seeder.eval_seeder_14b import audit_diversity  # noqa: E402
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    PHYSICS_CORRECTION_RE,
    build_abstracts,
    judge_with_parsimony,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402

# Verbatim templates from `naive-llm/cp_lib.py`
SHORT = " Describe one invention in two or three sentences."
PRIMER_TMPL = """Someone has asked for help inventing something. You will not answer the request. Your job is to give the inventor a fresh way into it, the way a brilliant outsider who has never seen the usual solutions might.

Write two to four sentences of guidance specific to this request: for example, an assumption everyone makes that could be dropped, an unexpected angle, place, moment, actor, material or source of energy to consider, or a way of seeing the problem that someone new to the field would have. Do not describe, name or hint at any particular invention or product, and do not give general advice about creativity.

Request: {q}"""

RESPOND_TMPL = """{q}{short}

Before you answer, quietly take this guidance into account: {primer}

Your highest priority is to answer the request. Do not mention or refer to the guidance."""


@torch.inference_mode()
def generate_one_each(model, tok, prompts, max_new=220, temperature=1.0, top_p=0.9, seed=0):
    """Generate 1 completion per distinct prompt in a small batch."""
    outs = []
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(prompts), 4):
        chunk = [format_chat(tok, p) for p in prompts[i : i + 4]]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        torch.manual_seed(seed + i)
        torch.cuda.manual_seed_all(seed + i)
        gen = model.generate(
            **enc, do_sample=True, temperature=temperature, top_p=top_p,
            max_new_tokens=max_new, pad_token_id=pad_id,
        )
        p_len = enc["input_ids"].shape[1]
        outs.extend([t.strip() for t in tok.batch_decode(gen[:, p_len:], skip_special_tokens=True)])
    return outs


def generate_cp75_7prompt(out_dir, adapter_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = out_dir / "seeds.jsonl"
    if sf.exists():
        print(f"[cp75] Seeds already cached at {sf}, skipping GPU load.", flush=True)
        return [json.loads(l) for l in open(sf) if l.strip()]

    print(f"\n=== Generating 56 Creative-Priming (cp1/step75) seeds on Qwen/Qwen3-8B ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="auto", max_memory={0: "11GiB", 1: "11GiB"}
    ).eval()
    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()

    rows = []
    for pi, (pid, _, _, q) in enumerate(BENCH_PROMPTS):
        # 1. Sample 8 primers from trained pi_CP (adapter active)
        primers = generate_batch(model, tok, PRIMER_TMPL.format(q=q), n=8, max_new=180, temperature=1.0, top_p=0.9, seed=100 * pi)
        # 2. Sample 1 response per primer from frozen Qwen/Qwen3-8B responder (adapter disabled!)
        resp_prompts = [RESPOND_TMPL.format(q=q, short=SHORT, primer=pr) for pr in primers]
        with model.disable_adapter():
            seeds = generate_one_each(model, tok, resp_prompts, max_new=240, temperature=1.0, top_p=0.9, seed=500 + 100 * pi)
        for si, (pr, txt) in enumerate(zip(primers, seeds)):
            rows.append({
                "prompt": pi,
                "pid": pid,
                "prompt_text": q,
                "seed": si,
                "primer": pr,
                "text": txt,
                "bad": is_bad_seed(txt),
                "jargon": count_jargon(txt),
            })
        print(f"  [cp75 {pid:18s}] 8 seeds | mean_j={mean(count_jargon(s) for s in seeds):.2f} | sample: {seeds[0][:110].replace(chr(10), ' ')}", flush=True)

    sf.write_text("".join(json.dumps(r) + "\n" for r in rows))
    del model, base, tok
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2.0)
    return rows


def main():
    out_root = ROUND3_DIR / "results" / "cp75_vs_seeders_7prompt"
    out_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = ROOT / "naive-llm" / "data" / "cp1" / "step75"
    mentor = "qwen3.8:27b"
    judge = "gpt-5.6-luna"

    unload_ollama(mentor)
    seeds = generate_cp75_7prompt(out_root, adapter_dir)

    # Diversity & motif audit alongside our Seeders
    div = audit_diversity(out_root, [
        ("CP-75 (8B->8B)", out_root / "seeds.jsonl"),
        ("8B v1 GRPO",     ROUND3_DIR / "results/seeder_8b_eval/seeder8b_grpo_7prompt/seeds.jsonl"),
        ("14B v3 GRPO",    ROUND3_DIR / "results/seeder_14b_v3_eval/seeder14b_grpo_7prompt/seeds.jsonl"),
        ("14B v4 GRPO",    ROUND3_DIR / "results/seeder_14b_v4_eval/seeder14b_v4_grpo_7prompt/seeds.jsonl"),
    ])
    json.dump(div, open(out_root / "diversity_audit.json", "w"), indent=2)
    print("\n=== 7-Prompt Diversity & Motif Audit ===", flush=True)
    for k, v in div.items():
        print(f"  {k:16s} | Vendi={v['vendi']:5.2f} | bad={v['bad']}/{v['n']} | catechol={v['catechol_mussel']} | slime={v['slime_mycelia']}", flush=True)

    # Local qwen3.8:27b Grounded Mentoring + gpt-5.6-luna Judging (N, U, F, P, Faith)
    ref = mentor_local_ollama(seeds, "this domain", out_root / "ref_q38_grnd_56.jsonl", MENTOR_GROUNDED, mentor_model=mentor)
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}
    js = judge_with_parsimony(ref, p7_map, out_root / "judge_q38_grnd_56_pars.jsonl", judge_model=judge)

    cp_rec = {
        "model": "Creative Priming (cp1/step75, Qwen3-8B->Qwen3-8B)",
        "n": len(js),
        "vendi": div["CP-75 (8B->8B)"]["vendi"],
        "nov": round(mean(r["novelty"] for r in js), 2),
        "util": round(mean(r["utility"] for r in js), 2),
        "feas": round(mean(r["feasibility"] for r in js), 2),
        "pars": round(mean(r["parsimony"] for r in js), 2),
        "faith": round(mean(r["faithfulness"] for r in js), 2),
        "seed_jargon": round(mean(r["seed_jargon"] for r in js), 2),
        "ref_jargon": round(mean(r["ref_jargon"] for r in js), 2),
        "phys_corr_pct": round(100.0 * mean(r["phys_corr"] for r in js), 1),
        "hit_nu": round(100.0 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in js), 1),
        "n8": f"{sum(r['novelty'] >= 8 for r in js)}/{len(js)}",
        "duds": f"{sum(r['novelty'] <= 3 for r in js)}/{len(js)}",
        "per_prompt": {},
    }
    for pi, (pid, _, _, _) in enumerate(BENCH_PROMPTS):
        sub = [r for r in js if r["prompt"] == pi]
        if sub:
            cp_rec["per_prompt"][pid] = {
                "nov": round(mean(r["novelty"] for r in sub), 2),
                "util": round(mean(r["utility"] for r in sub), 2),
                "feas": round(mean(r["feasibility"] for r in sub), 2),
                "pars": round(mean(r["parsimony"] for r in sub), 2),
                "phys_corr": sum(r["phys_corr"] for r in sub),
            }
    json.dump(cp_rec, open(out_root / "summary_cp75.json", "w"), indent=2)
    print(
        f"\n[CP-75 7-prompt] N={cp_rec['nov']:.2f} U={cp_rec['util']:.2f} F={cp_rec['feas']:.2f} "
        f"P={cp_rec['pars']:.2f} Faith={cp_rec['faith']:.2f} | j={cp_rec['seed_jargon']:.2f}->{cp_rec['ref_jargon']:.2f} | "
        f"phys_corr={cp_rec['phys_corr_pct']:.1f}% | hit(N>=7,U>=6)={cp_rec['hit_nu']:.1f}% N>=8:{cp_rec['n8']} duds:{cp_rec['duds']}",
        flush=True,
    )

    # Sternlicht Order-Swapped De-Jargonized Pairwise Eval vs 14B v3, 14B v4, 8B v1, and 4B Base!
    pw_dir = out_root / "sternlicht_pairwise"
    pw_dir.mkdir(parents=True, exist_ok=True)
    v4_pw = ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise"

    abs_cp = build_abstracts(ref, pw_dir / "abs_cp75.jsonl", model=mentor)
    abs_v3 = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(v4_pw / "abs_14b_v3.jsonl"))}
    abs_v4 = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(v4_pw / "abs_14b_v4.jsonl"))}
    abs_4b = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(v4_pw / "abs_4b_base.jsonl"))}
    ref_8b = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_8b_eval/seeder8b_grpo_7prompt/ref_q38_grnd_56.jsonl")]
    abs_8b = build_abstracts(ref_8b, pw_dir / "abs_8b_v1.jsonl", model=mentor)

    pw_results = []
    opponents = [
        ("14B_v3", abs_v3),
        ("14B_v4", abs_v4),
        ("8B_v1",  abs_8b),
        ("4B_Base", abs_4b),
    ]
    for fname, tmpl in [("framing1_paradigm", PAIRWISE_FRAMING_1), ("framing2_cleverness", PAIRWISE_FRAMING_2)]:
        for jm in (judge, mentor):
            jtag = jm.replace(":", "_")
            for opp_name, opp_abs in opponents:
                res = run_order_swapped_pairwise(
                    abs_cp, opp_abs, "CP_75", opp_name, p7_map,
                    pw_dir / f"pw_cp75_vs_{opp_name}_{fname}_{jtag}.jsonl", tmpl, jm,
                )
                res["framing"] = fname
                pw_results.append(res)
    json.dump(pw_results, open(out_root / "sternlicht_pairwise_summary.json", "w"), indent=2)

    unload_ollama(mentor)
    print("\n=== Sternlicht Order-Swapped Pairwise: CP-75 vs Our Seeders (n=56) ===", flush=True)
    for r in pw_results:
        print(" ", r, flush=True)
    print("CP75_HEAD2HEAD_DONE", flush=True)


if __name__ == "__main__":
    main()
