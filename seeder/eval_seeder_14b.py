"""Stage 4: Apples-to-Apples Evaluation of `Qwen3-14B-Base` Seeder (`v2.5`: 45-arena + low-Skywork GRPO).

Evaluates `14B-Base Seeder SFT` and `14B-Base Seeder GRPO` zero-shot on:
  - Held-out `dental` (n=36) & `neuroevolution` (n=36): raw + `qwen3.8:27b` Grounded & Paper + `gpt-5.6-luna` w/F & noF
  - Held-out 7-Prompt Multi-Domain Benchmark (n=56): `qwen3.8:27b` Grounded + `gpt-5.6-luna` w/F
  - Cross-prompt Vendi diversity & motif-reuse audit (`catechol/mussel`, `slime/mycelia`)
  - Side-by-side delta comparison against `8B-Base Seeder v1 GRPO` & `Qwen3-4B` references (`results/seeder_8b_eval/`).
"""
import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import (  # noqa: E402
    MENTOR_PAPER,
    TOPICS,
    dogma_rate,
    eval_mcq_model,
    judge_items,
    summarize_scores,
)
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from naive_service import MENTOR_GROUNDED, is_bad_seed  # noqa: E402
from runner import generate_batch  # noqa: E402
from seeder.eval_seeder import judge_7prompt, mentor_local_ollama  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402


def generate_chunked(model, tok, prompt, n=12, chunk=4, max_new=650, temperature=0.8, seed=0):
    outs = []
    done = 0
    ci = 0
    while done < n:
        k = min(chunk, n - done)
        outs.extend(generate_batch(model, tok, prompt, n=k, max_new=max_new, temperature=temperature, seed=seed + ci * 1000))
        done += k
        ci += 1
    return outs


def generate_14b_seeds(model_path, out_root, tag, topics=("dental", "neuroevolution"), run_7prompt=True, load_4bit=False):
    """Load 14B checkpoint (lossless bf16 across 2x16GB or optional 4-bit), generate all raw seeds + MCQ, then free VRAM."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    need_any = any(not (out_root / f"{tag}_{t}" / "seeds.jsonl").exists() for t in topics)
    if run_7prompt and not (out_root / f"{tag}_7prompt" / "seeds.jsonl").exists():
        need_any = True
    if not need_any:
        print(f"[gen:{tag}] All raw seeds already on disk, skipping GPU load.", flush=True)
        return

    print(f"\n=== Generating raw seeds for {tag} ({model_path}, 4bit={load_4bit}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    load_kw = dict(device_map="auto", max_memory={0: "14.5GiB", 1: "14.5GiB"})
    if load_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    else:
        load_kw["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw).eval()

    for t in topics:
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
                outs = generate_chunked(model, tok, q, n=12, chunk=4, max_new=650, temperature=0.8, seed=pi)
                for si, txt in enumerate(outs):
                    rows.append({"prompt": pi, "seed": si, "text": txt, "bad": is_bad_seed(txt)})
            (tdir / "seeds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            dg = dogma_rate(rows, t)
            json.dump({"arm": tag, "topic": t, "mcq": mcq, "dogma": dg, "bad": sum(r["bad"] for r in rows)},
                      open(tdir / "meta.json", "w"), indent=2)
            print(f"  [{t}:{tag}] Generated {len(rows)} seeds (bad={sum(r['bad'] for r in rows)}/{len(rows)}, core_dogma={dg['core_rate']:.3f})", flush=True)

    if run_7prompt:
        p7_dir = out_root / f"{tag}_7prompt"
        p7_dir.mkdir(parents=True, exist_ok=True)
        if not (p7_dir / "seeds.jsonl").exists():
            rows = []
            for pi, (pid, _, _, q) in enumerate(BENCH_PROMPTS):
                outs = generate_chunked(model, tok, q, n=8, chunk=4, max_new=650, temperature=0.85, seed=100 * pi)
                for si, txt in enumerate(outs):
                    rows.append({"prompt": pi, "pid": pid, "prompt_text": q, "seed": si, "text": txt, "bad": is_bad_seed(txt)})
            (p7_dir / "seeds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"  [7-prompt:{tag}] Generated {len(rows)} seeds (bad={sum(r['bad'] for r in rows)}/{len(rows)})", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2.0)


def audit_diversity(out_root, tags):
    """Compute Qwen3-Embedding-0.6B Vendi diversity & favorite-motif hit counts on 7-prompt raw seeds."""
    from transformers import AutoModel
    emb_path = "Qwen/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(emb_path, padding_side="left")
    emb_m = AutoModel.from_pretrained(emb_path, dtype=torch.bfloat16).to("cuda:0").eval()
    motifs = {
        "catechol_mussel": re.compile(r"\b(catechol|mussel|dopamine|polydopamine|byssus)\b", re.I),
        "slime_mycelia": re.compile(r"\b(slime mold|physarum|myceli\w*|hyphae)\b", re.I),
    }
    report = {}
    for label, p in tags:
        if not Path(p).exists():
            continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        txts = [r["text"] for r in rows]
        vecs = []
        with torch.inference_mode():
            for i in range(0, len(txts), 16):
                enc = tok(txts[i : i + 16], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda:0")
                h = emb_m(**enc).last_hidden_state[:, -1].float()
                h = torch.nn.functional.normalize(h, p=2, dim=-1)
                vecs.append(h.cpu().numpy())
        vecs = np.concatenate(vecs, axis=0)
        K = (vecs @ vecs.T) / len(vecs)
        ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
        vendi = float(math.exp(-float(np.sum(ev * np.log(ev)))))
        m_counts = {k: sum(1 for t in txts if rx.search(t)) for k, rx in motifs.items()}
        report[label] = {"n": len(txts), "vendi": round(vendi, 2), "bad": sum(1 for t in txts if is_bad_seed(t)), **m_counts}
    del emb_m, tok
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(1.5)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", default="/home/jimmy/code/creative-toolkit/models/seeder_14b/sft_merged")
    ap.add_argument("--grpo-model", default="/home/jimmy/code/creative-toolkit/models/seeder_14b/grpo_merged")
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "seeder_14b_eval"))
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--skip-sft", action="store_true", help="Only evaluate GRPO (saves ~15 min if SFT already checked)")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    unload_ollama(a.mentor)

    # PHASE A: PyTorch seed generation + diversity audit (Ollama VRAM = 0)
    if not a.skip_sft and (Path(a.sft_model) / "config.json").exists():
        generate_14b_seeds(a.sft_model, out_root, "seeder14b_sft", load_4bit=a.load_4bit)
    generate_14b_seeds(a.grpo_model, out_root, "seeder14b_grpo", load_4bit=a.load_4bit)

    div_report = audit_diversity(out_root, [
        ("8B v1 GRPO (ref)", ROUND3_DIR / "results/seeder_8b_eval/seeder8b_grpo_7prompt/seeds.jsonl"),
        ("8B v2 GRPO (ref)", ROUND3_DIR / "results/seeder_8b_v2_eval/seeder8b_v2_grpo_7prompt/seeds.jsonl"),
        ("14B v2.5 SFT",     out_root / "seeder14b_sft_7prompt/seeds.jsonl"),
        ("14B v2.5 GRPO",    out_root / "seeder14b_grpo_7prompt/seeds.jsonl"),
    ])
    json.dump(div_report, open(out_root / "diversity_audit.json", "w"), indent=2)
    print("\n=== 7-Prompt Diversity & Motif Reuse Audit ===", flush=True)
    for k, v in div_report.items():
        print(f"  {k:20s} | Vendi={v['vendi']:5.2f} | bad={v['bad']}/{v['n']} | catechol/mussel={v['catechol_mussel']} | slime/mycelia={v['slime_mycelia']}", flush=True)

    # PHASE B: Local qwen3.8:27b Mentoring + gpt-5.6-luna Judging
    arms = []
    if not a.skip_sft and (out_root / "seeder14b_sft_dental/seeds.jsonl").exists():
        arms.extend([
            ("14B-Base Seeder SFT (0-shot)",  "dental",         out_root / "seeder14b_sft_dental/seeds.jsonl",          out_root / "seeder14b_sft_dental"),
            ("14B-Base Seeder SFT (0-shot)",  "neuroevolution", out_root / "seeder14b_sft_neuroevolution/seeds.jsonl",  out_root / "seeder14b_sft_neuroevolution"),
        ])
    arms.extend([
        ("14B-Base Seeder GRPO (0-shot)", "dental",         out_root / "seeder14b_grpo_dental/seeds.jsonl",         out_root / "seeder14b_grpo_dental"),
        ("14B-Base Seeder GRPO (0-shot)", "neuroevolution", out_root / "seeder14b_grpo_neuroevolution/seeds.jsonl", out_root / "seeder14b_grpo_neuroevolution"),
    ])

    summary_rows = []
    for label, topic, seeds_path, odir in arms:
        seeds = [json.loads(l) for l in open(seeds_path) if l.strip()]
        n = len(seeds)
        print(f"\n=== Eval [{topic}] {label} (n={n}) ===", flush=True)
        js_raw = judge_items(seeds, topic, odir / "seeds_judge.jsonl", with_faithfulness=False, judge_model=a.judge)
        print(summarize_scores(js_raw, f"{label[:22]} RAW"), flush=True)

        desc = TOPICS[topic]["description"]
        arm_rec = {
            "label": label, "topic": topic, "n": n,
            "dogma_core": round(dogma_rate(seeds, topic)["core_rate"], 3),
            "raw_nov": round(mean(r["novelty"] for r in js_raw), 2),
            "raw_util": round(mean(r["utility"] for r in js_raw), 2),
            "raw_feas": round(mean(r["feasibility"] for r in js_raw), 2),
            "raw_n8": f"{sum(1 for r in js_raw if r['novelty'] >= 8)}/{len(js_raw)}",
        }
        for mkey, tmpl in [("grnd", MENTOR_GROUNDED), ("paper", MENTOR_PAPER)]:
            ref = mentor_local_ollama(seeds, desc, odir / f"ref_q38_{mkey}_{n}.jsonl", tmpl, mentor_model=a.mentor)
            jf = judge_items(ref, topic, odir / f"judge_q38_{mkey}_{n}_faith.jsonl", with_faithfulness=True, judge_model=a.judge)
            jnf = judge_items(ref, topic, odir / f"judge_q38_{mkey}_{n}_nofaith.jsonl", with_faithfulness=False, judge_model=a.judge)
            print(summarize_scores(jf,  f"{label[:20]} {mkey.upper()} w/F"), flush=True)
            print(summarize_scores(jnf, f"{label[:20]} {mkey.upper()} noF"), flush=True)
            arm_rec[f"{mkey}_wf_nov"] = round(mean(r["novelty"] for r in jf), 2)
            arm_rec[f"{mkey}_wf_util"] = round(mean(r["utility"] for r in jf), 2)
            arm_rec[f"{mkey}_wf_feas"] = round(mean(r["feasibility"] for r in jf), 2)
            arm_rec[f"{mkey}_wf_faith"] = round(mean(r["faithfulness"] for r in jf), 2)
            arm_rec[f"{mkey}_wf_hit"] = round(100 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in jf), 1)
            arm_rec[f"{mkey}_wf_n8"] = f"{sum(1 for r in jf if r['novelty'] >= 8)}/{len(jf)}"
            arm_rec[f"{mkey}_wf_duds"] = f"{sum(1 for r in jf if r['novelty'] <= 3)}/{len(jf)}"
            arm_rec[f"{mkey}_nof_nov"] = round(mean(r["novelty"] for r in jnf), 2)
            arm_rec[f"{mkey}_nof_n8"] = f"{sum(1 for r in jnf if r['novelty'] >= 8)}/{len(jnf)}"
        summary_rows.append(arm_rec)
        json.dump(summary_rows, open(out_root / "summary_single_topic.json", "w"), indent=2)

    # PHASE C: 7-Prompt Multi-Domain Benchmark
    p7_summary = []
    p7_arms = []
    if not a.skip_sft and (out_root / "seeder14b_sft_7prompt/seeds.jsonl").exists():
        p7_arms.append(("seeder14b_sft_7prompt", "14B-Base Seeder SFT (0-shot)"))
    p7_arms.append(("seeder14b_grpo_7prompt", "14B-Base Seeder GRPO (0-shot)"))

    for tag, label in p7_arms:
        pdir = out_root / tag
        seeds = [json.loads(l) for l in open(pdir / "seeds.jsonl") if l.strip()]
        print(f"\n=== 7-Prompt Multi-Domain Eval: {label} (n={len(seeds)}) ===", flush=True)
        ref = mentor_local_ollama(seeds, "this domain", pdir / "ref_q38_grnd_56.jsonl", MENTOR_GROUNDED, mentor_model=a.mentor)
        jf = judge_7prompt(ref, pdir / "judge_q38_grnd_56_faith.jsonl", judge_model=a.judge)
        print(summarize_scores(jf, label[:28]), flush=True)
        per_p = {}
        for pi, (pid, _, _, _) in enumerate(BENCH_PROMPTS):
            sub = [r for r in jf if r["prompt"] == pi]
            if sub:
                per_p[pid] = {
                    "nov": round(mean(r["novelty"] for r in sub), 2),
                    "util": round(mean(r["utility"] for r in sub), 2),
                    "feas": round(mean(r["feasibility"] for r in sub), 2),
                    "n8": sum(1 for r in sub if r["novelty"] >= 8),
                }
        p7_summary.append({
            "label": label, "n": len(jf),
            "nov": round(mean(r["novelty"] for r in jf), 2),
            "util": round(mean(r["utility"] for r in jf), 2),
            "feas": round(mean(r["feasibility"] for r in jf), 2),
            "faith": round(mean(r["faithfulness"] for r in jf), 2),
            "hit": round(100 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in jf), 1),
            "n8": f"{sum(1 for r in jf if r['novelty'] >= 8)}/{len(jf)}",
            "duds": f"{sum(1 for r in jf if r['novelty'] <= 3)}/{len(jf)}",
            "per_prompt": per_p,
        })
        json.dump(p7_summary, open(out_root / "summary_7prompt.json", "w"), indent=2)

    unload_ollama(a.mentor)
    print("\n================ FINAL 14B-BASE SEEDER SUMMARY ================", flush=True)
    for r in summary_rows:
        print(
            f"  [{r['topic'][:6]}] {r['label']:32s} | raw={r['raw_nov']:.2f} (U={r['raw_util']:.2f}) | "
            f"GRND w/F={r['grnd_wf_nov']:.2f} (U={r['grnd_wf_util']:.2f} F={r['grnd_wf_feas']:.2f} N>=8:{r['grnd_wf_n8']} duds:{r['grnd_wf_duds']}) | "
            f"PAPER w/F={r['paper_wf_nov']:.2f} (N>=8:{r['paper_wf_n8']})",
            flush=True,
        )
    print("\n--- 7-Prompt Multi-Domain (n=56, qwen3.8:27b Grounded Mentor) ---", flush=True)
    for r in p7_summary:
        print(
            f"  {r['label']:32s} | N={r['nov']:.2f} U={r['util']:.2f} F={r['feas']:.2f} "
            f"hit={r['hit']:4.0f}% N>=8:{r['n8']} duds:{r['duds']}",
            flush=True,
        )
    print("STAGE4_14B_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
