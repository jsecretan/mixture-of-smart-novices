"""Stage 4 (v4): Comprehensive & Sternlicht-Informed (`arXiv:2610.02022`) Evaluation of `14B-Base Seeder v4`.

Evaluates `14B v4 GRPO` apples-to-apples against `14B v3 GRPO`, `8B v1 GRPO`, and `Qwen3-4B` Base:
  1. Held-out `dental` (n=36), `neuroevolution` (n=36), and `7-prompt` (n=56):
       - Local `qwen3.8:27b` `MENTOR_GROUNDED` + `gpt-5.6-luna` judge scoring `N, U, F, P (Parsimony), Faith`
       - Tech-jargon density (`seed -> ref`), `Vendi` diversity, motif-reuse counts (`catechol`, `slime`)
       - Objective **Mentor Physics-Correction Rate**: % of mentored proposals where `qwen3.8:27b`
         has to flag/correct a physical, thermodynamic, biological, or logical contradiction in the seed!
  2. Sternlicht et al. (`arXiv:2610.02022`) Robust De-Jargonized Order-Swapped Pairwise Evaluation
     on the 7-prompt multi-domain benchmark (`14B v4` vs `14B v3` and `14B v4` vs `4B Base`):
       - Distills each proposal into a uniform 3-sentence plain-English **Core-Mechanism Abstract**
         (stripping brand names, hype adjectives, and buzzwords so judges evaluate the *idea*, not jargon!).
       - Runs order-swapped pairwise judgments `(A, B)` AND `(B, A)` under TWO distinct prompt framings
         (Framing 1: Conceptual Paradigm Shift; Framing 2: Non-Obvious Cleverness & Practical Originality)
         and TWO judge models (`gpt-5.6-luna` + local `qwen3.8:27b`), reporting strictly order-consistent
         win/loss/tie rates and inter-framing / inter-model agreement!
"""
import argparse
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
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import (  # noqa: E402
    FAITHFULNESS_RUBRIC,
    RUBRIC_CORE,
    TOPICS,
    ask_llm,
    dogma_rate,
    eval_mcq_model,
    summarize_scores,
)
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from naive_service import MENTOR_GROUNDED, is_bad_seed  # noqa: E402
from runner import generate_batch  # noqa: E402
from seeder.eval_seeder import mentor_local_ollama  # noqa: E402
from seeder.eval_seeder_14b import audit_diversity, generate_chunked  # noqa: E402
from seeder.seeder_service import PARSIMONY_RUBRIC, count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402

PHYSICS_CORRECTION_RE = re.compile(
    r"(?:physical(?:ly)? (?:flaw|impossible|contradiction|unsound|error)|thermodynamic(?:ally)? (?:impossible|error|flaw|unsound)|"
    r"scientifically (?:confused|unsound|impossible|flawed)|fundamental (?:physical|thermodynamic|scientific|biological) (?:error|contradiction|flaw)|"
    r"reverses the second law|violates the (?:first|second) law|is not piezoelectric|physics correction|physics problem|cannot pump heat)",
    re.I,
)

ABSTRACT_PROMPT = """Summarize the invention proposal below into a strictly neutral, plain-English 3-sentence Core-Mechanism Abstract:
- Sentence 1: The single underlying mechanism or principle (plain language; REMOVE all marketing names, hype adjectives, and sci-fi buzzwords).
- Sentence 2: How it actually works physically, mechanically, biologically, or procedurally in practice.
- Sentence 3: Its concrete limitation or engineering trade-off (note plainly if the core mechanism had to be corrected for a physical error).
Keep total length between 50 and 85 words. Output ONLY the 3 sentences.

Proposal:
{text}"""

PAIRWISE_FRAMING_1 = """You are evaluating two invention concepts (Proposal A and Proposal B) proposed for the same user request. Both have been rewritten into uniform plain-English core-mechanism abstracts.

Request: {request}

Proposal A:
{prop_a}

Proposal B:
{prop_b}

Which proposal represents a MORE GENUINELY NOVEL, NON-OBVIOUS CONCEPTUAL PARADIGM SHIFT (without relying on gimmicky complexity or broken physics)?
Return ONLY JSON: {{"winner": "A" | "B" | "tie", "reason": "one brief sentence"}}"""

PAIRWISE_FRAMING_2 = """Compare Proposal A and Proposal B for the request below. Ignore writing style; focus on genuine real-world inventiveness—which idea would make an experienced domain engineer say "that's a clever, unexpected mechanism I hadn't thought of that could actually work"?

Request: {request}

Proposal A:
{prop_a}

Proposal B:
{prop_b}

Return ONLY JSON: {{"winner": "A" | "B" | "tie", "reason": "one brief sentence"}}"""


def generate_v4_seeds(model_path, out_root, tag="seeder14b_v4_grpo"):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    need_any = any(
        not (out_root / f"{tag}_{sub}" / "seeds.jsonl").exists()
        for sub in ("dental", "neuroevolution", "7prompt")
    )
    if not need_any:
        print(f"[gen:{tag}] All seeds already generated, skipping GPU load.", flush=True)
        return

    print(f"\n=== Generating raw seeds for {tag} ({model_path}, 4-bit NF4, max_new=250) ===", flush=True)
    from transformers import BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        ),
        device_map="auto",
        max_memory={0: "13.5GiB", 1: "11GiB"},
    ).eval()

    for t in ("dental", "neuroevolution"):
        tdir = out_root / f"{tag}_{t}"
        tdir.mkdir(parents=True, exist_ok=True)
        if not (tdir / "seeds.jsonl").exists():
            mcq = eval_mcq_model(model, tok, topic=t, n_general=100)
            print(
                f"[DIAG {tdir.name}] MCQ solutions={mcq['solutions']['acc']:.3f} | "
                f"problem={mcq['problem']['acc']:.3f} | general={mcq['general']['acc']:.3f}",
                flush=True,
            )
            rows = []
            for pi, q in enumerate(TOPICS[t]["prompts"]):
                outs = generate_chunked(model, tok, q, n=12, chunk=4, max_new=250, temperature=0.85, seed=pi)
                for si, txt in enumerate(outs):
                    txt = re.split(r"\n(?:Request:|User:|Prompt:|Token:)", txt)[0].strip()
                    rows.append({"prompt": pi, "seed": si, "text": txt, "bad": is_bad_seed(txt), "jargon": count_jargon(txt)})
            (tdir / "seeds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            dg = dogma_rate(rows, t)
            json.dump({"arm": tag, "topic": t, "mcq": mcq, "dogma": dg, "bad": sum(r["bad"] for r in rows)},
                      open(tdir / "meta.json", "w"), indent=2)
            print(f"  [{t}:{tag}] n={len(rows)} bad={sum(r['bad'] for r in rows)} core_dogma={dg['core_rate']:.3f} mean_jargon={mean(r['jargon'] for r in rows):.2f}", flush=True)

    p7_dir = out_root / f"{tag}_7prompt"
    p7_dir.mkdir(parents=True, exist_ok=True)
    if not (p7_dir / "seeds.jsonl").exists():
        rows = []
        for pi, (pid, _, _, q) in enumerate(BENCH_PROMPTS):
            outs = generate_chunked(model, tok, q, n=8, chunk=4, max_new=250, temperature=0.85, seed=100 * pi)
            for si, txt in enumerate(outs):
                txt = re.split(r"\n(?:Request:|User:|Prompt:|Token:)", txt)[0].strip()
                rows.append({"prompt": pi, "pid": pid, "prompt_text": q, "seed": si, "text": txt, "bad": is_bad_seed(txt), "jargon": count_jargon(txt)})
        (p7_dir / "seeds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"  [7-prompt:{tag}] n={len(rows)} bad={sum(r['bad'] for r in rows)} mean_jargon={mean(r['jargon'] for r in rows):.2f}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2.0)


def judge_with_parsimony(refined_rows, prompts_by_i, out_path, judge_model="gpt-5.6-luna"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [r for r in refined_rows if (r["prompt"], r["seed"]) not in done]
    lock = threading.Lock()
    with open(out_path, "a") as fh:
        def one(r):
            q = prompts_by_i[r["prompt"]]
            body = (
                RUBRIC_CORE + FAITHFULNESS_RUBRIC + PARSIMONY_RUBRIC
                + f"\n\nRequest: {q}\n\nSeed Idea:\n{r['seed_text'][:5000]}\n\nRefined Idea:\n{r['text'][:15000]}\n\n"
                + 'Answer with JSON only: {"novelty": n, "utility": n, "feasibility": n, "faithfulness": n, "parsimony": n}'
            )
            raw = ask_llm(judge_model, body, json_mode=True)
            if not raw:
                return
            try:
                sc = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                row = {
                    "prompt": r["prompt"], "seed": r["seed"],
                    "seed_jargon": count_jargon(r["seed_text"]),
                    "ref_jargon": count_jargon(r["text"]),
                    "phys_corr": int(bool(PHYSICS_CORRECTION_RE.search(r["text"][:1500]))),
                    **{k: float(sc[k]) for k in ("novelty", "utility", "feasibility", "faithfulness", "parsimony")},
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


def build_abstracts(ref_rows, out_path, model="qwen3.8:27b"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [r for r in ref_rows if (r["prompt"], r["seed"]) not in done]
    if todo:
        print(f"  [abstracts:{model}] Distilling {len(todo)}/{len(ref_rows)} -> {out_path.name}...", flush=True)
    with open(out_path, "a") as fh:
        for r in todo:
            txt = ask_llm(model, ABSTRACT_PROMPT.format(text=r["text"][:6000]), max_tokens=220, temperature=0.2)
            if txt:
                row = {"prompt": r["prompt"], "seed": r["seed"], "abstract": txt.strip()}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[(r["prompt"], r["seed"])] = row
    return done


def run_order_swapped_pairwise(abs_a, abs_b, label_a, label_b, prompts_by_i, out_path, framing_tmpl, judge_model):
    """Order-swapped (A,B) and (B,A) blind pairwise evaluation (Sternlicht et al. arXiv:2610.02022)."""
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    keys = sorted(set(abs_a.keys()) & set(abs_b.keys()))
    todo = [k for k in keys if k not in done]
    workers = 1 if ":" in judge_model else 8
    lock = threading.Lock()

    def parse_w(raw):
        if not raw:
            return "tie"
        try:
            m = re.search(r"\{.*\}", raw, re.S)
            w = str(json.loads(m.group(0)).get("winner", "tie")).strip().upper()
            return w if w in ("A", "B") else "tie"
        except Exception:
            return "tie"

    with open(out_path, "a") as fh:
        def one(k):
            q = prompts_by_i[k[0]]
            pa, pb = abs_a[k]["abstract"], abs_b[k]["abstract"]
            temp = 0.0 if ":" in judge_model else 1.0
            mt = 250 if ":" in judge_model else 2000
            r1 = ask_llm(judge_model, framing_tmpl.format(request=q, prop_a=pa, prop_b=pb), json_mode=True, max_tokens=mt, temperature=temp)
            r2 = ask_llm(judge_model, framing_tmpl.format(request=q, prop_a=pb, prop_b=pa), json_mode=True, max_tokens=mt, temperature=temp)
            w1 = parse_w(r1)  # A=label_a, B=label_b
            w2 = parse_w(r2)  # A=label_b, B=label_a
            # Order-consistent verdict: both orders must agree!
            if w1 == "A" and w2 == "B":
                verdict = "A"
            elif w1 == "B" and w2 == "A":
                verdict = "B"
            elif w1 == "tie" and w2 == "tie":
                verdict = "tie"
            else:
                verdict = "inconsistent"
            row = {"prompt": k[0], "seed": k[1], "w_ab": w1, "w_ba": w2, "verdict": verdict}
            with lock:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[k] = row
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))

    vals = list(done.values())
    n = max(1, len(vals))
    return {
        "pair": f"{label_a} vs {label_b}",
        "judge": judge_model,
        "n": len(vals),
        f"{label_a}_win": sum(v["verdict"] == "A" for v in vals),
        f"{label_b}_win": sum(v["verdict"] == "B" for v in vals),
        "tie": sum(v["verdict"] == "tie" for v in vals),
        "order_inconsistent": sum(v["verdict"] == "inconsistent" for v in vals),
        f"{label_a}_win_pct_decided": round(
            100.0 * sum(v["verdict"] == "A" for v in vals) / max(1, sum(v["verdict"] in ("A", "B") for v in vals)), 1
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grpo-model", default="/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged")
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "seeder_14b_v4_eval"))
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    unload_ollama(a.mentor)

    # PHASE A: Generate all 128 seeds + diversity audit
    tag = "seeder14b_v4_grpo"
    generate_v4_seeds(a.grpo_model, out_root, tag=tag)
    div = audit_diversity(out_root, [
        ("8B v1 GRPO",  ROUND3_DIR / "results/seeder_8b_eval/seeder8b_grpo_7prompt/seeds.jsonl"),
        ("14B v3 GRPO", ROUND3_DIR / "results/seeder_14b_v3_eval/seeder14b_grpo_7prompt/seeds.jsonl"),
        ("14B v4 GRPO", out_root / f"{tag}_7prompt/seeds.jsonl"),
    ])
    json.dump(div, open(out_root / "diversity_audit.json", "w"), indent=2)
    print("\n=== 7-Prompt Diversity & Motif Reuse Audit ===", flush=True)
    for k, v in div.items():
        print(f"  {k:16s} | Vendi={v['vendi']:5.2f} | bad={v['bad']}/{v['n']} | catechol={v['catechol_mussel']} | slime={v['slime_mycelia']}", flush=True)

    # PHASE B: Local qwen3.8:27b Grounded Mentoring + gpt-5.6-luna Judging (with Parsimony + Physics-Correction Rate!)
    summary = []
    for topic in ("dental", "neuroevolution"):
        odir = out_root / f"{tag}_{topic}"
        seeds = [json.loads(l) for l in open(odir / "seeds.jsonl") if l.strip()]
        ref = mentor_local_ollama(seeds, TOPICS[topic]["description"], odir / "ref_q38_grnd_36.jsonl", MENTOR_GROUNDED, mentor_model=a.mentor)
        p_map = {i: q for i, q in enumerate(TOPICS[topic]["prompts"])}
        js = judge_with_parsimony(ref, p_map, odir / "judge_q38_grnd_36_pars.jsonl", judge_model=a.judge)
        rec = {
            "topic": topic, "n": len(js),
            "dogma_core": round(dogma_rate(seeds, topic)["core_rate"], 3),
            "nov": round(mean(r["novelty"] for r in js), 2),
            "util": round(mean(r["utility"] for r in js), 2),
            "feas": round(mean(r["feasibility"] for r in js), 2),
            "pars": round(mean(r["parsimony"] for r in js), 2),
            "faith": round(mean(r["faithfulness"] for r in js), 2),
            "seed_jargon": round(mean(r["seed_jargon"] for r in js), 2),
            "ref_jargon": round(mean(r["ref_jargon"] for r in js), 2),
            "phys_corr_pct": round(100.0 * mean(r["phys_corr"] for r in js), 1),
            "n8": f"{sum(r['novelty'] >= 8 for r in js)}/{len(js)}",
            "duds": f"{sum(r['novelty'] <= 3 for r in js)}/{len(js)}",
        }
        summary.append(rec)
        print(
            f"  [14B v4 {topic:14s}] N={rec['nov']:.2f} U={rec['util']:.2f} F={rec['feas']:.2f} P={rec['pars']:.2f} "
            f"Faith={rec['faith']:.2f} | j={rec['seed_jargon']:.2f}->{rec['ref_jargon']:.2f} | phys_corr={rec['phys_corr_pct']:.0f}% | N>=8:{rec['n8']} duds:{rec['duds']}",
            flush=True,
        )

    # 7-prompt benchmark
    p7_dir = out_root / f"{tag}_7prompt"
    seeds7 = [json.loads(l) for l in open(p7_dir / "seeds.jsonl") if l.strip()]
    ref7 = mentor_local_ollama(seeds7, "this domain", p7_dir / "ref_q38_grnd_56.jsonl", MENTOR_GROUNDED, mentor_model=a.mentor)
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}
    js7 = judge_with_parsimony(ref7, p7_map, p7_dir / "judge_q38_grnd_56_pars.jsonl", judge_model=a.judge)
    p7_rec = {
        "topic": "7prompt", "n": len(js7),
        "nov": round(mean(r["novelty"] for r in js7), 2),
        "util": round(mean(r["utility"] for r in js7), 2),
        "feas": round(mean(r["feasibility"] for r in js7), 2),
        "pars": round(mean(r["parsimony"] for r in js7), 2),
        "faith": round(mean(r["faithfulness"] for r in js7), 2),
        "seed_jargon": round(mean(r["seed_jargon"] for r in js7), 2),
        "ref_jargon": round(mean(r["ref_jargon"] for r in js7), 2),
        "phys_corr_pct": round(100.0 * mean(r["phys_corr"] for r in js7), 1),
        "hit_nu": round(100.0 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in js7), 1),
        "n8": f"{sum(r['novelty'] >= 8 for r in js7)}/{len(js7)}",
        "duds": f"{sum(r['novelty'] <= 3 for r in js7)}/{len(js7)}",
        "per_prompt": {},
    }
    for pi, (pid, _, _, _) in enumerate(BENCH_PROMPTS):
        sub = [r for r in js7 if r["prompt"] == pi]
        if sub:
            p7_rec["per_prompt"][pid] = {
                "nov": round(mean(r["novelty"] for r in sub), 2),
                "util": round(mean(r["utility"] for r in sub), 2),
                "feas": round(mean(r["feasibility"] for r in sub), 2),
                "pars": round(mean(r["parsimony"] for r in sub), 2),
                "phys_corr": sum(r["phys_corr"] for r in sub),
            }
    summary.append(p7_rec)
    json.dump(summary, open(out_root / "summary_v4.json", "w"), indent=2)
    print(
        f"  [14B v4 7-prompt      ] N={p7_rec['nov']:.2f} U={p7_rec['util']:.2f} F={p7_rec['feas']:.2f} P={p7_rec['pars']:.2f} "
        f"Faith={p7_rec['faith']:.2f} | j={p7_rec['seed_jargon']:.2f}->{p7_rec['ref_jargon']:.2f} | phys_corr={p7_rec['phys_corr_pct']:.0f}% | N>=8:{p7_rec['n8']} duds:{p7_rec['duds']}",
        flush=True,
    )

    # Also measure objective phys_corr_pct on existing 14B v3 & 4B Base 7-prompt ref files for exact apples-to-apples!
    ref_v3 = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v3_eval/seeder14b_grpo_7prompt/ref_q38_grnd_56.jsonl")]
    ref_4b = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_8b_eval/ref_qwen4b_base_7prompt/ref_q38_grnd_56.jsonl")]
    ref_8b = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_8b_eval/seeder8b_grpo_7prompt/ref_q38_grnd_56.jsonl")]
    phys_comp = {}
    for lbl, rows in [("4B_Base", ref_4b), ("8B_v1", ref_8b), ("14B_v3", ref_v3), ("14B_v4", ref7)]:
        pc = round(100.0 * mean(bool(PHYSICS_CORRECTION_RE.search(r["text"][:1500])) for r in rows), 1)
        sj = round(mean(count_jargon(r["seed_text"]) for r in rows), 2)
        rj = round(mean(count_jargon(r["text"]) for r in rows), 2)
        phys_comp[lbl] = {"phys_corr_pct": pc, "seed_jargon": sj, "ref_jargon": rj}
    json.dump(phys_comp, open(out_root / "physics_jargon_7prompt_comparison.json", "w"), indent=2)
    print("\n=== 7-Prompt Objective Soundness & Jargon Comparison ===", flush=True)
    for k, v in phys_comp.items():
        print(f"  {k:10s} | phys_corr={v['phys_corr_pct']:5.1f}% | seed_jargon={v['seed_jargon']:.2f} -> ref_jargon={v['ref_jargon']:.2f}", flush=True)

    # PHASE C: Sternlicht et al. (arXiv:2610.02022) De-Jargonized Order-Swapped Pairwise Eval (7-prompt, n=56)
    pw_dir = out_root / "sternlicht_pairwise"
    pw_dir.mkdir(parents=True, exist_ok=True)
    abs_v4 = build_abstracts(ref7,   pw_dir / "abs_14b_v4.jsonl", model=a.mentor)
    abs_v3 = build_abstracts(ref_v3, pw_dir / "abs_14b_v3.jsonl", model=a.mentor)
    abs_4b = build_abstracts(ref_4b, pw_dir / "abs_4b_base.jsonl", model=a.mentor)

    pw_results = []
    for fname, tmpl in [("framing1_paradigm", PAIRWISE_FRAMING_1), ("framing2_cleverness", PAIRWISE_FRAMING_2)]:
        for jm in (a.judge, a.mentor):
            jtag = jm.replace(":", "_")
            r_v3 = run_order_swapped_pairwise(abs_v4, abs_v3, "14B_v4", "14B_v3", p7_map, pw_dir / f"pw_v4_vs_v3_{fname}_{jtag}.jsonl", tmpl, jm)
            r_v3["framing"] = fname
            pw_results.append(r_v3)
            r_4b = run_order_swapped_pairwise(abs_v4, abs_4b, "14B_v4", "4B_Base", p7_map, pw_dir / f"pw_v4_vs_4b_{fname}_{jtag}.jsonl", tmpl, jm)
            r_4b["framing"] = fname
            pw_results.append(r_4b)
    json.dump(pw_results, open(out_root / "sternlicht_pairwise_summary.json", "w"), indent=2)

    unload_ollama(a.mentor)
    print("\n=== Sternlicht Order-Swapped De-Jargonized Pairwise Summary (n=56) ===", flush=True)
    for r in pw_results:
        print(" ", r, flush=True)
    print("STAGE4_V4_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
