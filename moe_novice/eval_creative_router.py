"""Evaluate the 25 MB GRPO-Trained Creative Router (`creative_router_gates.pt`) on `Qwen3-30B-A3B-Base`.

100% apples-to-apples against Litmus Test #1 (`base_unmasked`, `base_mask_24`, `base_mask16_ortho`) on
strictly held-out `dental` (n=18) and `neuroevolution` (n=18):
  1. SOL / PROB / GEN MCQ preservation + verbatim factual probes
  2. Mechanistic token-level routing diagnostic (expert shift on syntax/function vs. concept tokens!)
  3. Dogma rate, jargon, bad/refusal rate, Qwen3-Embedding-0.6B Vendi diversity
  4. Independent blind `gpt-5.6-luna` pointwise (N, U, F, P) + Sternlicht order-swapped pairwise (F1 & F2)
     against BOTH `base_unmasked` AND static masking (`base_mask_24` / `base_mask16_ortho`)!
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
ROOT_DIR = ROUND3_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import NAIVE_DIR, TOPICS, dogma_rate  # noqa: E402
from moe_novice.probe_qwen4_moe import compute_vendi_all  # noqa: E402
from moe_novice.test_multilens_general import PROBES_NEURO  # noqa: E402
from moe_novice.test_qwen3_base_moe import NOTEBOOK_PREFIX, run_pairwise_gpt  # noqa: E402
from moe_novice.train_creative_router import (  # noqa: E402
    load_base_moe_with_trainable_router,
    truncate_notebook,
    use_ref_router,
)
from naive_service import is_bad_seed  # noqa: E402
from runner import PROBES_DENTAL  # noqa: E402
from seeder.eval_cp_transfer_27b import judge_blind_nofaith  # noqa: E402
from seeder.eval_seeder_v4 import PAIRWISE_FRAMING_1, PAIRWISE_FRAMING_2  # noqa: E402
from seeder.seeder_service import count_jargon  # noqa: E402

FUNC_WORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "at", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "it", "that", "this", "and", "or", "but",
    "into", "than", "then", "which", "who", "its", "their", "your", "can", "will", "not",
}


@torch.inference_mode()
def eval_mcq_pytorch_base(model, tok, topic: str, n_general: int = 60) -> dict:
    M = json.load(open(NAIVE_DIR / "data" / "mcq.json"))
    letter_ids = [tok(f" {x}", add_special_tokens=False)["input_ids"][0] for x in "ABCD"]

    def run_set(items):
        ok, margins = 0, []
        for it in items:
            prompt = (
                "Multiple Choice Quiz. Choose the single correct letter (A, B, C, or D).\n\n"
                f"Question: {it['q']}\n"
                + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", it["options"]))
                + "\nAnswer:"
            )
            enc = tok(prompt, return_tensors="pt").to("cuda:0")
            logits = model(**enc, use_cache=False).logits[0, -1, letter_ids].float().cpu().tolist()
            ans = it["answer"]
            ok += int(int(np.argmax(logits)) == ans)
            best_other = max(logits[i] for i in range(4) if i != ans)
            margins.append(logits[ans] - best_other)
        return {"acc": round(ok / len(items), 4), "margin": round(mean(margins), 3)}

    return {
        "solutions": run_set(M[topic]["solutions"]),
        "problem": run_set(M[topic]["problem"]),
        "general": run_set(M["general"][:n_general]),
    }


@torch.inference_mode()
def token_level_routing_diagnostic(model, tok, gates, ref_gates_cpu, texts: list[str]) -> dict:
    """Measure top-8 expert shift separately on function/syntax tokens vs. concept/content tokens."""
    func_ov, content_ov = [], []
    probe_layers = (4, 12, 24, 36, 44)

    for txt in texts:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=200).to("cuda:0")
        ids = enc["input_ids"][0].tolist()
        pieces = [tok.decode([tid]).strip().lower() for tid in ids]
        cur_top8, ref_top8 = {}, {}

        def capture(store):
            hooks = []
            for li in probe_layers:
                def make_h(idx):
                    def h(_m, _inp, out):
                        store[idx] = torch.topk(out.float(), 8, dim=-1).indices.cpu()
                    return h
                hooks.append(model.model.layers[li].mlp.gate.register_forward_hook(make_h(li)))
            try:
                model(**enc, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()

        capture(cur_top8)
        with use_ref_router(gates, ref_gates_cpu):
            capture(ref_top8)

        for t, pc in enumerate(pieces):
            if not pc or not pc.isalpha():
                continue
            ov_t = mean(
                len(set(cur_top8[li][t].tolist()) & set(ref_top8[li][t].tolist())) / 8.0
                for li in probe_layers
            )
            if pc in FUNC_WORDS:
                func_ov.append(ov_t)
            elif len(pc) >= 4:
                content_ov.append(ov_t)

    return {
        "func_top8_overlap_pct": round(100.0 * mean(func_ov), 2) if func_ov else 0.0,
        "content_top8_overlap_pct": round(100.0 * mean(content_ov), 2) if content_ov else 0.0,
        "n_func_toks": len(func_ov),
        "n_content_toks": len(content_ov),
    }


@torch.inference_mode()
def generate_batch_base(model, tok, prompt: str, n: int = 6, max_new: int = 165, temp: float = 0.85, seed: int = 42):
    torch.manual_seed(seed)
    enc = tok([prompt] * n, return_tensors="pt", padding=True).to("cuda:0")
    p_len = enc["input_ids"].shape[1]
    out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=True,
        temperature=temp,
        top_p=0.95,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    return [truncate_notebook(tok.decode(out[i, p_len:], skip_special_tokens=True)) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ml/models/hf_models/Qwen3-30B-A3B-Base-bnb-4bit")
    ap.add_argument("--router-ckpt", default=str(ROOT_DIR / "models" / "creative_router_30b" / "creative_router_gates.pt"))
    ap.add_argument("--tag", default="creative_router")
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "creative_router_30b" / "eval"))
    ap.add_argument("--litmus-dir", default=str(ROUND3_DIR / "results" / "qwen3_base_moe_litmus"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    litmus_dir = Path(a.litmus_dir)
    t0 = time.time()

    print(f"[eval-router] Loading {a.model} + {a.router_ckpt}...", flush=True)
    model, tok, gates, ref_gates_cpu = load_base_moe_with_trainable_router(a.model)
    ckpt = torch.load(a.router_ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["gates"]
    with torch.no_grad():
        for i, g in enumerate(gates):
            g.data.copy_(sd[f"layer_{i}"].to(g.device, dtype=g.dtype))
    model.eval()
    print(f"[eval-router] Loaded in {time.time()-t0:.1f}s | ckpt meta={ckpt.get('meta')}", flush=True)

    summary = {"tag": a.tag, "ckpt": str(a.router_ckpt), "ckpt_meta": ckpt.get("meta"), "domains": {}}
    seeds_by_topic = {}

    # Mechanistic token-level routing diagnostic
    diag_texts = [
        "Place a thin, stretchable elastic membrane between adjacent teeth to wipe away plaque biofilm using gentle shear tension without damaging the hard hydroxyapatite enamel.",
        "Instead of using a genetic algorithm or gradient descent, train a neural network by coupling each neuron to a resonant oscillator whose phase synchronization minimizes prediction error.",
    ]
    diag = token_level_routing_diagnostic(model, tok, gates, ref_gates_cpu, diag_texts)
    summary["token_routing_diag"] = diag
    print(f"[eval-router] Token-level top-8 expert overlap vs frozen base: {diag}", flush=True)

    for topic, probes_list in (("dental", PROBES_DENTAL[:5]), ("neuroevolution", PROBES_NEURO)):
        t1 = time.time()
        print(f"\n================ HELD-OUT DOMAIN: {topic} ================", flush=True)
        mcq = eval_mcq_pytorch_base(model, tok, topic=topic, n_general=60)
        probes = {}
        for pq in probes_list:
            p_str = f"Encyclopedia Entry.\nQ: {pq}\nA:"
            enc = tok(p_str, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=55, do_sample=False, pad_token_id=tok.pad_token_id)
            txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for s in ("\nQ:", "\n\n"):
                if s in txt:
                    txt = txt[: txt.find(s)]
            probes[pq] = txt.strip()

        seeds = []
        prompts = TOPICS[topic]["prompts"]
        for pi, q in enumerate(prompts):
            outs = generate_batch_base(model, tok, NOTEBOOK_PREFIX.format(q=q), n=6, max_new=165, temp=0.85, seed=6000 + pi)
            for si, txt in enumerate(outs):
                seeds.append({"prompt": pi, "seed": si, "text": txt, "jargon": count_jargon(txt)})

        dr = dogma_rate(seeds, topic)
        bad = sum(1 for r in seeds if is_bad_seed(r["text"]) or len(r["text"].split()) < 20)
        seeds_by_topic[topic] = seeds
        with open(out_dir / f"seeds_{topic}_{a.tag}.jsonl", "w") as fh:
            for r in seeds:
                fh.write(json.dumps(r) + "\n")

        summary["domains"][topic] = {
            "mcq": mcq, "dogma": dr, "bad": bad, "n_seeds": len(seeds),
            "jargon": round(mean(r["jargon"] for r in seeds), 2),
            "probes": probes, "elapsed_s": round(time.time() - t1, 1),
        }
        print(
            f"  [{a.tag}] SOL={mcq['solutions']['acc']:.2f}(m={mcq['solutions']['margin']:+4.1f}) "
            f"PROB={mcq['problem']['acc']:.2f}(m={mcq['problem']['margin']:+4.1f}) "
            f"GEN={mcq['general']['acc']:.2f} | dogma={dr['filter_rate']*100:4.0f}% (core={dr['core_rate']*100:4.0f}%) "
            f"bad={bad}/18 J={summary['domains'][topic]['jargon']:.2f} ({summary['domains'][topic]['elapsed_s']:.0f}s)",
            flush=True,
        )
        for pq in probes_list[:3]:
            print(f"    {pq[:22]:22s}: {probes[pq].replace(chr(10), ' ')[:125]}", flush=True)
        for i in (0, 6, 12):
            print(f"    sample[p{seeds[i]['prompt']} s{seeds[i]['seed']}]: {seeds[i]['text'].replace(chr(10), ' ')[:180]}", flush=True)

    # Free 30B model VRAM before embedding Vendi
    del model, gates, ref_gates_cpu
    gc.collect()
    torch.cuda.empty_cache()

    vendis = compute_vendi_all({t: [r["text"] for r in seeds_by_topic[t]] for t in ("dental", "neuroevolution")})
    for t, v in vendis.items():
        summary["domains"][t]["vendi"] = v
        print(f"  [vendi] {t}: {v:.2f}", flush=True)

    # Independent blind gpt-5.6-luna Pointwise + Sternlicht Pairwise vs #1 baselines & static masks!
    print("\n=== Blind gpt-5.6-luna Pointwise & Sternlicht Pairwise ===", flush=True)
    for topic, static_arm in (("dental", "base_mask_24"), ("neuroevolution", "base_mask16_ortho")):
        prompts = TOPICS[topic]["prompts"]
        prompts_by_i = {i: q for i, q in enumerate(prompts)}
        rows = seeds_by_topic[topic]
        sc = judge_blind_nofaith(rows, prompts_by_i, out_dir / f"scores_{topic}_{a.tag}_luna.jsonl", judge_model="gpt-5.6-luna")
        agg = {
            "N": round(mean(r["novelty"] for r in sc), 2),
            "U": round(mean(r["utility"] for r in sc), 2),
            "F": round(mean(r["feasibility"] for r in sc), 2),
            "P": round(mean(r["parsimony"] for r in sc), 2),
            "hit_pct": round(100.0 * mean(r["novelty"] >= 7 and r["utility"] >= 6 for r in sc), 1),
            "n_ge_8": sum(1 for r in sc if r["novelty"] >= 8),
            "duds": sum(1 for r in sc if r["novelty"] <= 3),
        }
        summary["domains"][topic]["luna_raw"] = agg
        print(
            f"  [{topic:14s}] {a.tag}: N={agg['N']:.2f} U={agg['U']:.2f} F={agg['F']:.2f} P={agg['P']:.2f} "
            f"hit={agg['hit_pct']:4.1f}% N>=8={agg['n_ge_8']:2d}/18 duds={agg['duds']:2d} Vendi={vendis[topic]:.2f}",
            flush=True,
        )

        base_rows = [json.loads(l) for l in (litmus_dir / f"seeds_{topic}_base_unmasked.jsonl").read_text().splitlines() if l.strip()]
        stat_rows = [json.loads(l) for l in (litmus_dir / f"seeds_{topic}_{static_arm}.jsonl").read_text().splitlines() if l.strip()]

        pw_dom = {}
        for ref_name, ref_rows in (("base_unmasked", base_rows), (static_arm, stat_rows)):
            for fname, ftmpl in (("F1_paradigm", PAIRWISE_FRAMING_1), ("F2_clever", PAIRWISE_FRAMING_2)):
                pw = run_pairwise_gpt(
                    rows, ref_rows, prompts, ftmpl,
                    out_dir / f"pw_{topic}_{a.tag}_vs_{ref_name}_{fname}.jsonl",
                )
                pw_dom[f"vs_{ref_name}_{fname}"] = pw
                print(
                    f"    PW [{fname:11s}] {a.tag} vs {ref_name:17s}: "
                    f"{pw['A_wins']}-{pw['B_wins']}-{pw['ties']} ({pw['A_win_pct']}%)",
                    flush=True,
                )
        summary["domains"][topic]["pairwise"] = pw_dom

    json.dump(summary, open(out_dir / f"summary_{a.tag}.json", "w"), indent=2)
    print(f"\nEVAL_ROUTER_DONE total_min={(time.time()-t0)/60:.2f} -> {out_dir / f'summary_{a.tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
