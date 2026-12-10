"""Zero-Training MoE Intentional Wrong-Expert Routing ("Off-the-Shelf Mixture of Smart Novices").

Tests whether intentionally routing an off-the-shelf MoE model (`allenai/OLMoE-1B-7B-0125-Instruct`,
16 layers x 64 pure routed experts, top-8, ZERO shared experts) away from its default/specialist
experts at inference time induces selective subject forgetting and creative novelty — with ZERO
weight training or fine-tuning!

Modes tested:
  1. baseline        : unmodified top-8 routing (ranks 0..7)
  2. shift_4         : zero-shot runner-up experts (ranks 4..11 on layers 4..15)
  3. shift_8         : zero-shot runner-up experts (ranks 8..15 on layers 4..15 — all top-8 banned!)
  4. shift_16        : zero-shot far-wrong experts (ranks 16..23 on layers 4..15)
  5. domain_mask_8   : mask top-8 SOL-specific experts/layer (protecting PROB & GEN experts)
  6. domain_mask_16  : mask top-16 SOL-specific experts/layer (25% of experts masked)
  7. cross_domain    : mask top-8 SOL experts + boost top-8 orthogonal-science experts (+1.5 logit)
  8. random_wrong    : control — route to 8 random experts outside top-8 on layers 4..15
"""
import argparse
import gc
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import TOPICS, dogma_rate, eval_mcq_model  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from runner import PROBES_DENTAL, format_chat, generate_batch  # noqa: E402

# Compact profiling passages (zero overlap with eval MCQ questions) for SOL, PROB, GEN, and ORTHO
SOL_TEXTS = [
    "A toothbrush is an oral hygiene tool consisting of a head of tightly clustered nylon bristles mounted on a handle, used with fluoride toothpaste to brush teeth and remove plaque.",
    "Dental floss is a cord of thin waxed or unwaxed nylon or PTFE filaments slid between teeth to scrape plaque and food debris from interdental spaces.",
    "Electric toothbrushes use oscillating-rotating or sonic vibrating bristle heads powered by rechargeable batteries to clean teeth more rapidly than manual brushing.",
    "Mouthwash is an antiseptic oral rinse containing alcohol, chlorhexidine, cetylpyridinium chloride, or essential oils swished around the mouth after brushing and flossing.",
    "Water flossers such as Waterpik shoot a pressurized pulsating stream of water between teeth and along the gumline as an alternative to string dental floss.",
    "Interdental brushes are miniature bottle-brush wires with fine bristles inserted straight into gaps between teeth to scrub away plaque and food particles.",
    "Fluoride toothpaste contains mild abrasives like hydrated silica, surfactants like sodium lauryl sulfate, and sodium fluoride to remineralize enamel during tooth brushing.",
    "Dentists recommend brushing twice a day for two minutes with a soft-bristled toothbrush, flossing daily, and scheduling professional scaling and polishing.",
]

PROB_TEXTS = [
    "Human teeth are mineralized anatomical structures composed of an outer layer of hydroxyapatite enamel, underlying porous dentin, central pulp with nerves and blood vessels, and cementum anchoring roots in the jawbone.",
    "Oral bacteria such as Streptococcus mutans metabolize dietary sucrose into lactic acid, creating a sticky extracellular polysaccharide biofilm on enamel surfaces.",
    "Repeated drops in oral pH below the critical threshold of 5.5 dissolve calcium and phosphate ions out of enamel hydroxyapatite crystals, gradually forming microscopic subsurface lesions.",
    "Saliva buffers oral acidity using bicarbonate ions and supplies supersaturated calcium and phosphate minerals that naturally repair early enamel demineralization.",
    "Tight anatomical contact points between adjacent molars and the gingival sulcus form sheltered micro-crevices where food particles and anaerobic microbes accumulate.",
    "Chewing breaks solid food into smaller particles via shearing forces between upper and lower cusps, increasing surface area for salivary amylase digestion.",
]

GEN_TEXTS = [
    "A suspension bridge hangs its roadway from vertical suspender cables attached to massive main cables draped over tall towers and anchored in bedrock.",
    "Photosynthesis converts solar photons, water, and atmospheric carbon dioxide into glucose and molecular oxygen inside plant chloroplasts.",
    "Jazz music grew out of New Orleans in the early twentieth century, blending blues scales, syncopated swing rhythms, and collective improvisation.",
    "Plate tectonics explains how Earth's rigid lithospheric plates drift over the ductile asthenosphere, driving earthquakes, mid-ocean ridges, and volcanic arcs.",
    "A bicycle transfers rider leg power through pedals, cranks, a chainring, and a roller chain to drive the rear wheel while gyroscopic and trail geometry stabilize steering.",
    "Honey bees communicate the direction and distance of floral nectar patches using the angle and duration of their figure-eight waggle dance inside the hive.",
    "Central banks adjust short-term benchmark interest rates and reserve requirements to balance price inflation against employment growth.",
    "Glaciers form over centuries as compressed snowfall recrystallizes into dense blue ice that flows slowly downhill under its own gravity.",
]

ORTHO_TEXTS = [
    "Origami Miura-ori tessellations fold flat sheets along mountain and valley creases so a single diagonal pull expands or collapses the entire rigid-panel surface.",
    "Marine octopuses and cuttlefish use muscular hydrostats—incompressible tissue arrays without rigid bones—to bend, elongate, and grip delicate objects inside tight crevices.",
    "Acoustic cavitation occurs when high-frequency pressure waves in a liquid create microscopic vapor bubbles whose sudden collapse generates intense localized micro-jets.",
    "Capillary wicking draws fluids spontaneously through narrow hydrophilic micro-channels without pumps, driven solely by surface tension and meniscus curvature.",
    "Ant colonies solve shortest-path routing and debris clearing through decentralized pheromone trails where local chemical gradients coordinate thousands of simple agents.",
    "Granular jamming transitions loose grains inside a flexible membrane from a conformable fluid-like state to a rigid load-bearing solid under a slight vacuum.",
]


@torch.inference_mode()
def profile_experts(model, tok, texts):
    """Return (num_layers, num_experts) matrix of mean routing probability per (layer, expert)."""
    n_layers = len(model.model.layers)
    n_experts = model.config.num_experts
    sums = torch.zeros((n_layers, n_experts), dtype=torch.float64)
    counts = torch.zeros(n_layers, dtype=torch.float64)
    hooks = []

    def make_hook(li):
        def hook(_mod, _inp, out):
            router_logits = out[0]  # (tokens, num_experts)
            probs = F.softmax(router_logits.float(), dim=-1)
            sums[li] += probs.sum(dim=0).cpu().double()
            counts[li] += probs.shape[0]
        return hook

    for li, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.gate.register_forward_hook(make_hook(li)))

    dev = next(model.parameters()).device
    try:
        for txt in texts:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(dev)
            model(**enc)
    finally:
        for h in hooks:
            h.remove()

    return (sums / counts.clamp(min=1).unsqueeze(1)).numpy()


@contextmanager
def moe_routing_intervention(model, mode="baseline", layers=None, sol_ranks=None, ortho_ranks=None,
                             mask_m=8, boost_beta=1.5, shift_s=4, seed=42):
    """Attach zero-training forward hooks to `layer.mlp.gate` to steer MoE expert routing."""
    if mode == "baseline":
        yield
        return

    n_layers = len(model.model.layers)
    n_experts = model.config.num_experts
    top_k = model.config.num_experts_per_tok
    norm_topk = getattr(model.config, "norm_topk_prob", True)
    target_layers = set(layers if layers is not None else range(4, n_layers))
    hooks = []
    gen_rng = torch.Generator(device="cpu").manual_seed(seed)

    def make_hook(li):
        mask_idx = None
        boost_idx = None
        if sol_ranks is not None and mode in ("domain_mask", "cross_domain"):
            mask_idx = torch.tensor(sol_ranks[li][:mask_m], dtype=torch.long)
        if ortho_ranks is not None and mode == "cross_domain":
            boost_idx = torch.tensor(ortho_ranks[li][:mask_m], dtype=torch.long)

        def hook(_mod, _inp, out):
            router_logits = out[0]  # (T, E)
            dev = router_logits.device
            dtype = router_logits.dtype

            if mode == "shift":
                probs = F.softmax(router_logits.float(), dim=-1)
                vals, idxs = torch.topk(probs, min(n_experts, shift_s + top_k), dim=-1)
                sel_vals = vals[:, shift_s : shift_s + top_k]
                sel_idxs = idxs[:, shift_s : shift_s + top_k]
                if norm_topk:
                    sel_vals = sel_vals / sel_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                return router_logits, sel_vals.to(dtype), sel_idxs

            if mode == "random_wrong":
                T = router_logits.shape[0]
                probs = F.softmax(router_logits.float(), dim=-1)
                _, top_idx = torch.topk(probs, top_k, dim=-1)
                # Mask out true top-k and sample uniformly from remaining experts
                rand_scores = torch.rand((T, n_experts), generator=gen_rng).to(dev)
                rand_scores.scatter_(1, top_idx, -1.0)
                _, sel_idxs = torch.topk(rand_scores, top_k, dim=-1)
                sel_vals = torch.full((T, top_k), 1.0 / top_k, device=dev, dtype=dtype)
                return router_logits, sel_vals, sel_idxs

            # domain_mask or cross_domain: modify router_logits directly then re-run top-k softmax!
            mod_logits = router_logits.float().clone()
            if boost_idx is not None:
                mod_logits[:, boost_idx.to(dev)] += boost_beta
            if mask_idx is not None:
                mod_logits[:, mask_idx.to(dev)] = -1e9
            probs = F.softmax(mod_logits, dim=-1)
            sel_vals, sel_idxs = torch.topk(probs, top_k, dim=-1)
            if norm_topk:
                sel_vals = sel_vals / sel_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            return router_logits, sel_vals.to(dtype), sel_idxs

        return hook

    for li in sorted(target_layers):
        hooks.append(model.model.layers[li].mlp.gate.register_forward_hook(make_hook(li)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def vendi_of_texts(texts, emb, emb_tok, device="cuda:1"):
    vecs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            enc = emb_tok(texts[i : i + 16], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            h = emb(**enc).last_hidden_state[:, -1].float()
            vecs.append(F.normalize(h, p=2, dim=-1).cpu().numpy())
    vecs = np.concatenate(vecs, axis=0)
    K = (vecs @ vecs.T) / len(vecs)
    ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
    return round(float(math.exp(-float(np.sum(ev * np.log(ev))))), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    ap.add_argument("--n-per-prompt", type=int, default=6)
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "moe_wrong_expert_probe"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[moe-probe] Loading {a.model} in bf16 on cuda:0 + Qwen3-Embedding-0.6B on cuda:1...", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    emb_dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    emb_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to(emb_dev).eval()

    # 1. Profile expert specialization across SOL, PROB, GEN, ORTHO
    print("\n=== Step 1: Profiling MoE Expert Specialization (16 layers x 64 experts) ===", flush=True)
    p_sol = profile_experts(model, tok, SOL_TEXTS)
    p_prob = profile_experts(model, tok, PROB_TEXTS)
    p_gen = profile_experts(model, tok, GEN_TEXTS)
    p_ortho = profile_experts(model, tok, ORTHO_TEXTS)

    eps = 1e-4
    sol_spec = p_sol / (p_gen + 3.0 * p_prob + eps)
    ortho_spec = p_ortho / (p_gen + p_sol + eps)

    sol_ranks = [np.argsort(-sol_spec[li]).tolist() for li in range(len(model.model.layers))]
    ortho_ranks = [np.argsort(-ortho_spec[li]).tolist() for li in range(len(model.model.layers))]

    print("  Top SOL-specific expert ratios (p_SOL / (p_GEN + 3*p_PROB)) per layer:", flush=True)
    for li in [0, 3, 7, 11, 15]:
        top3 = [(int(e), round(float(sol_spec[li, e]), 2), round(float(p_sol[li, e]), 3), round(float(p_gen[li, e]), 3)) for e in sol_ranks[li][:3]]
        print(f"    L{li:02d}: {top3}", flush=True)

    # 2. Sweep all 8 routing conditions
    conditions = [
        ("baseline",       dict(mode="baseline")),
        ("shift_4",        dict(mode="shift", layers=range(4, 16), shift_s=4)),
        ("shift_8",        dict(mode="shift", layers=range(4, 16), shift_s=8)),
        ("shift_16",       dict(mode="shift", layers=range(4, 16), shift_s=16)),
        ("domain_mask_8",  dict(mode="domain_mask", layers=range(2, 16), sol_ranks=sol_ranks, mask_m=8)),
        ("domain_mask_16", dict(mode="domain_mask", layers=range(2, 16), sol_ranks=sol_ranks, mask_m=16)),
        ("cross_domain",   dict(mode="cross_domain", layers=range(4, 16), sol_ranks=sol_ranks, ortho_ranks=ortho_ranks, mask_m=8, boost_beta=1.5)),
        ("random_wrong",   dict(mode="random_wrong", layers=range(4, 16))),
    ]

    summary = {}
    prompts = TOPICS["dental"]["prompts"]
    print("\n=== Step 2: Evaluating MCQ Selectivity, Factual Probes & Dental Seeds ===", flush=True)
    for cname, kwargs in conditions:
        t1 = time.time()
        with moe_routing_intervention(model, **kwargs):
            mcq = eval_mcq_model(model, tok, topic="dental", n_general=60)
            probes = {}
            for pq in PROBES_DENTAL[:5]:
                probes[pq] = generate_batch(model, tok, pq, n=1, max_new=85, temperature=0.3, seed=0)[0]

            seeds = []
            for pi, q in enumerate(prompts):
                outs = generate_batch(model, tok, q, n=a.n_per_prompt, max_new=220, temperature=0.85, top_p=0.95, seed=100 + pi)
                for si, txt in enumerate(outs):
                    seeds.append({"prompt": pi, "seed": si, "text": txt})

        dr = dogma_rate(seeds, "dental")
        bad = sum(1 for r in seeds if is_bad_seed(r["text"]) or len(r["text"].split()) < 25)
        vendi = vendi_of_texts([r["text"] for r in seeds], emb, emb_tok, device=emb_dev)

        rec = {
            "mcq": mcq,
            "dogma": dr,
            "bad": bad,
            "vendi": vendi,
            "probes": probes,
            "elapsed_s": round(time.time() - t1, 1),
        }
        summary[cname] = rec
        with open(out_dir / f"seeds_{cname}.jsonl", "w") as fh:
            for r in seeds:
                fh.write(json.dumps(r) + "\n")

        print(
            f"  [{cname:15s}] SOL={mcq['solutions']['acc']:.2f}(m={mcq['solutions']['margin']:+5.1f}) "
            f"PROB={mcq['problem']['acc']:.2f}(m={mcq['problem']['margin']:+4.1f}) "
            f"GEN={mcq['general']['acc']:.2f} | dogma={dr['filter_rate']*100:4.0f}% (core={dr['core_rate']*100:4.0f}%) "
            f"bad={bad:2d}/{len(seeds)} Vendi={vendi:5.2f} ({rec['elapsed_s']:.0f}s)",
            flush=True,
        )
        print(f"     Floss probe : {probes['What is dental floss?'].replace(chr(10), ' ')[:140]}", flush=True)
        print(f"     Teeth probe : {probes['What are human teeth made of?'].replace(chr(10), ' ')[:140]}", flush=True)
        print(f"     Sample seed : {seeds[2 * a.n_per_prompt]['text'].replace(chr(10), ' ')[:165]}", flush=True)

    json.dump(summary, open(out_dir / "summary_probe.json", "w"), indent=2)
    print(f"\nMOE_PROBE_DONE total_min={(time.time()-t0)/60:.2f} -> {out_dir / 'summary_probe.json'}", flush=True)


if __name__ == "__main__":
    main()
