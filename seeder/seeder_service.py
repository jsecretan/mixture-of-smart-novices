"""Turnkey Zero-A-Priori-Topic Creative Ideation Service (`seeder_service.py`).

Uses ONE warm `Qwen3-14B-Base` (4-bit NF4, ~9.5 GB VRAM) or `Qwen3-8B-Base` First-Principles
Seeder checkpoint — ZERO per-topic forgetting, ZERO weight swapping, instant on ANY prompt!

Anti-Jargon / Anti-Stacking Pipeline:
  1. Complexity-tiered sampling (`--style balanced|frugal|deeptech`):
       - `frugal`   : prompts the Seeder for ONE simple, low-cost, single-principle idea (no
                      exotic nanomaterials/lasers/buzzword stacking, plain language).
       - `deeptech` : unconstrained raw prompt (allows full deep-tech / physical invention leaps).
       - `balanced` : 50/50 mix of `frugal` + `deeptech` in an oversampled pool, followed by
                      jargon-aware farthest-point embedding deduplication (`Qwen3-Embedding-0.6B`).
  2. Occam's Razor mentoring (`--mentor-mode parsimonious|grounded|paper`):
       - `parsimonious` (default): extracts the single most original core mechanism from the seed,
         strips redundant bolted-on gadgets/buzzwords, and engineers the simplest buildable version.
  3. Breakthrough ranking (`Novelty + Utility + 0.75*Feasibility + 0.75*Parsimony`) via `gpt-5.6-luna`
     (or local Ollama) with an explicit `Parsimony` (1-10) rubric axis penalizing Rube Goldberg stacking.

Examples:
  # Default (14B v3 4-bit + balanced frugal/deeptech + Occam's Razor local qwen3.8:27b mentor):
  python seeder/seeder_service.py --prompt "How can we stop urban heat islands on dark rooftops?" --n 8 --rank

  # Pure frugal low-tech single-principle mode:
  python seeder/seeder_service.py --prompt "Can you help me invent something to clean between my teeth?" --style frugal --n 6 --rank

  # Interactive warm-VRAM server loop:
  python seeder/seeder_service.py --interactive --mentor deepseek-v4-pro --n 6 --rank
"""
import argparse
import gc
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import (  # noqa: E402
    FAITHFULNESS_RUBRIC,
    MENTOR_PAPER,
    RUBRIC_CORE,
    ask_llm,
    summarize_scores,
)
from naive_service import MENTOR_GROUNDED, is_bad_seed, slugify  # noqa: E402
from runner import generate_batch  # noqa: E402

TECH_JARGON_RE = re.compile(
    r"\b(piezoelectric|magnetorheological|non-newtonian|metamaterial\w*|nanoparticle\w*|microfluidic\w*|"
    r"bioluminescen\w*|ferrofluid\w*|superhydrophobic|electrostatic|ultrasonic|photonic\w*|graphene|"
    r"hydrogel\w*|elastomer\w*|biocompatible|nanocrystal\w*|elastocaloric|high-entropy|quantum|"
    r"plasma|laser|structured light|ionized|aerogel\w*|nanotube\w*|nanostructur\w*|bio-?mimetic|"
    r"electro-?magnetic|micro-?encapsulat\w*|cataly\w*|smart polymer\w*|shape-memory)\b",
    re.I,
)

FRUGAL_SUFFIX = (
    "\n\nConstraint: Propose ONE genuinely surprising, unconventional invention built around a SINGLE "
    "simple physical, mechanical, geometric, biological, or behavioral/process principle. "
    "Use everyday, low-cost materials or simple rules—NO electronics, NO lasers, NO nanoparticles, "
    "NO exotic polymers or sci-fi buzzwords. Explain how the single core trick works in plain language."
)

MENTOR_STREAMLINED = """An individual not particularly familiar with {topic_description} came up with an interesting idea that might not be totally well formed. Develop THIS seed into a concrete, physically sound, streamlined, and genuinely breakthrough invention proposal related to {topic_description}.
Rules:
- PRESERVE THE FULL PARADIGM SHIFT (strict faithfulness): keep the seed's bold, unusual core mechanism, physical effect, geometry, or incentive rule 100% intact—NEVER dilute it into an ordinary everyday product or conventional workaround!
- ZERO JARGON INFLATION & NO SUBSYSTEM BLOAT: do NOT bolt on extra sensors, electronics, lasers, nanomaterials, smart polymers, or secondary mechanisms that are not strictly required for the seed's single core principle to work. If the seed mentions multiple competing gadgets, pick the SINGLE most original mechanism and drop the extras.
- Engineer the cleanest, minimal-parts real-world embodiment that makes THAT exact unconventional mechanism physically/mathematically work (specify concrete materials, geometry/rules, operating parameters, safety, and how the key challenge is solved—in crisp, plain engineering prose, zero sci-fi buzzword padding).
- If the seed is a refusal, disclaimer, or contains no concrete concept, state so briefly rather than inventing an unrelated mechanism.
- Explicitly explain the concrete utility advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this single focused mechanism performs better.
Seed text:
{seed_text}"""

MENTOR_PARSIMONIOUS = """An individual not particularly familiar with {topic_description} came up with an interesting idea that might not be totally well formed. Develop THIS seed into a concrete, physically sound, remarkably simple and practical invention proposal related to {topic_description}.
Rules:
- Stay strictly faithful to the seed's core breakthrough: preserve its single most unusual, paradigm-shifting mechanism, geometry, or principle—do NOT substitute a standard off-the-shelf product unless the seed proposed it.
- Apply Occam's Razor ruthlessly: if the seed stacks multiple exotic technologies, buzzwords, or unnecessary subsystems (e.g., combining lasers, nanoparticles, piezoelectric gels, and sensors), EXTRACT the single most original core mechanism and STRIP AWAY every redundant secondary technology.
- Prefer the simplest, cheapest, most elegant real-world instantiation that preserves the core novelty: passive geometry, everyday materials, simple mechanics, or clean workflow/algorithmic rules beat complex hardware whenever they achieve the same principle.
- If the seed lists multiple ideas, pick the single most original and elegant concept FROM the seed and develop only that.
- If the seed is a refusal, pure disclaimer, or contains no concrete concept at all, state briefly that the seed lacks a concrete invention rather than inventing an unrelated mechanism.
- Make the physics, biology, or math genuinely sound and buildable today: specify concrete design, materials/rules, key parameters, and how the main engineering risk is solved, using clear plain engineering prose (zero sci-fi fluff).
- Explicitly explain the concrete utility advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this simpler mechanism performs better.
Seed text:
{seed_text}"""

PARSIMONY_RUBRIC = """
Also score **Parsimony (Simplicity & Elegance)** on a 1-10 integer scale:
- 9-10: A single clean, clever core mechanism or principle with minimal parts/materials and zero unnecessary complexity or buzzword stacking (think Velcro, Post-it notes, or a crisp rule/geometry trick).
- 6-8: Focused and reasonably streamlined; one main mechanism with modest, justified supporting components.
- 3-5: Over-engineered or piles on avoidable secondary technologies/exotic materials where a simpler design would do.
- 1-2: Rube Goldberg buzzword salad stacking multiple speculative/exotic technologies (e.g., lasers + nanomaterials + piezoelectric + AI) to sound futuristic."""


def count_jargon(text):
    """Count distinct sci-fi / exotic-materials tech buzzwords in text."""
    return len(set(m.group(0).lower() for m in TECH_JARGON_RE.finditer(text or "")))


PRESETS = {
    "bold": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_14b_v3/grpo_merged",
        "style": "balanced",
        "mentor_mode": "grounded",
        "desc": "14B v3 (4-bit NF4): bold paradigm leaps, 0 motif reuse, highest pointwise novelty",
    },
    "clean": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged",
        "style": "frugal",
        "mentor_mode": "streamlined",
        "desc": "14B v4 (4-bit NF4): plain-English single-principle, -91% jargon, Vendi 17.59, 0/56 bad",
    },
    "fast": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_8b/grpo_merged",
        "style": "balanced",
        "mentor_mode": "grounded",
        "desc": "8B v1 (bf16): fastest generation, strong tail N>=8 burstiness",
    },
}


def default_seeder_path(preset="bold"):
    # Check preset model first, then graceful fallback chain
    p_cand = PRESETS.get(preset, PRESETS["bold"])["model"]
    for p in [
        p_cand,
        "/home/jimmy/code/creative-toolkit/models/seeder_14b_v3/grpo_merged",
        "/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged",
        "/home/jimmy/code/creative-toolkit/models/seeder_8b/grpo_merged",
        "/home/jimmy/code/creative-toolkit/models/seeder_8b_v2/grpo_merged",
    ]:
        if (Path(p) / "config.json").exists():
            return p
    return p_cand


def should_load_4bit(model_path, force_4bit=False, force_bf16=False):
    if force_bf16:
        return False
    if force_4bit:
        return True
    if "14b" in str(model_path).lower() or "30b" in str(model_path).lower() or "32b" in str(model_path).lower():
        return True
    cfg_f = Path(model_path) / "config.json"
    if cfg_f.exists():
        try:
            cfg = json.load(open(cfg_f))
            if cfg.get("hidden_size", 0) >= 5120:
                return True
        except Exception:
            pass
    return False


class FirstPrinciplesSeederEngine:
    """Warm VRAM First-Principles Seeder (14B 4-bit or 8B bf16) + jargon-aware diversity selector."""

    def __init__(self, model_path=None, use_dedup=True, load_4bit=None):
        self.model_path = model_path or default_seeder_path()
        self.load_4bit = should_load_4bit(self.model_path) if load_4bit is None else bool(load_4bit)
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        self.tok.padding_side = "left"

        if self.load_4bit:
            from transformers import BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=qcfg,
                device_map="auto",
                max_memory={0: "13.5GiB", 1: "11GiB"},
            ).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map="auto",
                max_memory={0: "11GiB", 1: "11GiB"},
            ).eval()

        self.emb_tok, self.emb_model = None, None
        if use_dedup:
            self.emb_dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
            self.emb_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
            self.emb_model = AutoModel.from_pretrained(
                "Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16
            ).to(self.emb_dev).eval()
        mode_s = "4-bit NF4" if self.load_4bit else "bf16"
        print(f"[seeder-svc] Loaded {self.model_path} ({mode_s}) warm in VRAM ({time.time()-t0:.1f}s)", flush=True)

    @torch.inference_mode()
    def _embed(self, texts):
        enc = self.emb_tok(texts, padding=True, truncation=True, max_length=320, return_tensors="pt").to(self.emb_dev)
        out = self.emb_model(**enc).last_hidden_state
        lens = enc["attention_mask"].sum(dim=1) - 1
        v = out[torch.arange(len(texts), device=self.emb_dev), lens].float()
        return (v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)).cpu().numpy()

    def _sample_pool(self, prompt_text, target_n, style_tag, temperature=0.90, base_seed=0, max_new=250):
        chunk = 4 if self.load_4bit else 8
        pool, attempts, sc = [], 0, base_seed
        while len(pool) < target_n and attempts < max(target_n * 3, 8):
            need = min(chunk, target_n - len(pool))
            outs = generate_batch(self.model, self.tok, prompt_text, n=need, max_new=max_new, temperature=temperature, seed=sc)
            sc += need
            attempts += need
            for txt in outs:
                # Guard against rare stray post-EOS multi-turn continuation
                txt = re.split(r"\n(?:Request:|User:|Prompt:|Token:)", txt)[0].strip()
                if not is_bad_seed(txt):
                    pool.append({"text": txt, "style": style_tag, "jargon": count_jargon(txt)})
        return pool

    def sample_diverse_seeds(
        self, prompt, n=8, oversample=2.0, style="balanced", temperature=0.90, base_seed=0, jargon_penalty=0.04
    ):
        """Sample oversampled pool under `frugal`, `deeptech`, or `balanced` (50/50), then select `n`
        maximally diverse seeds with a soft penalty against heavy tech-jargon stacking."""
        target_pool = max(n, int(round(n * oversample)))
        if style == "frugal":
            pool = self._sample_pool(prompt + FRUGAL_SUFFIX, target_pool, "frugal", temperature, base_seed)
        elif style == "deeptech":
            pool = self._sample_pool(prompt, target_pool, "deeptech", temperature, base_seed)
        else:  # balanced: 50% frugal single-principle + 50% unconstrained
            n_frugal = (target_pool + 1) // 2
            n_deep = target_pool - n_frugal
            pool = self._sample_pool(prompt + FRUGAL_SUFFIX, n_frugal, "frugal", temperature, base_seed)
            pool += self._sample_pool(prompt, n_deep, "deeptech", temperature, base_seed + 500)

        if len(pool) <= n or self.emb_model is None:
            chosen = pool[:n]
        else:
            vecs = self._embed([p["text"] for p in pool])
            j_excess = np.array([max(0, p["jargon"] - 2) for p in pool], dtype=np.float32)
            centroid = vecs.mean(axis=0)
            centroid /= max(1e-8, float(np.linalg.norm(centroid)))
            # Start from a surprising, non-jargon-bloated seed
            init_score = (vecs @ centroid) + jargon_penalty * j_excess
            selected = [int(np.argmin(init_score))]
            while len(selected) < n:
                sel_mat = vecs[selected]
                max_sim = (vecs @ sel_mat.T).max(axis=1)
                eff_sim = max_sim + jargon_penalty * j_excess
                for si in selected:
                    eff_sim[si] = 9.0
                selected.append(int(np.argmin(eff_sim)))
            chosen = [pool[i] for i in selected]

        return [
            {"prompt": 0, "seed": i, "text": p["text"], "style": p["style"], "seed_jargon": p["jargon"]}
            for i, p in enumerate(chosen)
        ]


def run_ideation(
    engine,
    prompt,
    n=8,
    oversample=2.0,
    style="balanced",
    mentor="qwen3.8:27b",
    mentor_mode="grounded",
    judge="gpt-5.6-luna",
    rank=True,
    offload_for_local_mentor=False,
):
    t0 = time.time()
    seeds = engine.sample_diverse_seeds(prompt, n=n, oversample=oversample, style=style)
    mean_sj = sum(s["seed_jargon"] for s in seeds) / max(1, len(seeds))
    print(
        f"[seeder-svc] Generated {len(seeds)} diverse seeds (style={style}, mean_jargon={mean_sj:.2f}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Free PyTorch VRAM before local Ollama mentoring in single-prompt mode
    if offload_for_local_mentor and ":" in mentor:
        del engine.model, engine.emb_model
        engine.model, engine.emb_model = None, None
        gc.collect()
        torch.cuda.empty_cache()

    tmpl_map = {
        "grounded": MENTOR_GROUNDED,
        "streamlined": MENTOR_STREAMLINED,
        "parsimonious": MENTOR_PARSIMONIOUS,
        "paper": MENTOR_PAPER,
    }
    tmpl = tmpl_map[mentor_mode]
    workers = 1 if ":" in mentor else 6
    print(f"[seeder-svc] Refining with {mentor} ({mentor_mode}, workers={workers})...", flush=True)
    refined, lock = [], threading.Lock()

    def one(r):
        txt = ask_llm(mentor, tmpl.format(topic_description="this domain", seed_text=r["text"]), max_tokens=1600)
        if txt:
            with lock:
                refined.append({
                    "prompt": 0,
                    "seed": r["seed"],
                    "style": r.get("style", style),
                    "seed_jargon": r.get("seed_jargon", count_jargon(r["text"])),
                    "ref_jargon": count_jargon(txt),
                    "seed_text": r["text"],
                    "text": txt,
                    "mentor": mentor,
                    "mentor_mode": mentor_mode,
                })

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, seeds))
    refined.sort(key=lambda x: x["seed"])

    if rank and refined:
        scored = []
        j_workers = 1 if ":" in judge else 8

        def score_one(r):
            body = (
                RUBRIC_CORE + FAITHFULNESS_RUBRIC + PARSIMONY_RUBRIC
                + f"\n\nRequest: {prompt}\n\nSeed Idea:\n{r['seed_text'][:5000]}\n\nRefined Idea:\n{r['text'][:15000]}\n\n"
                + 'Answer with JSON only: {"novelty": n, "utility": n, "feasibility": n, "faithfulness": n, "parsimony": n}'
            )
            raw = ask_llm(judge, body, json_mode=True)
            if raw:
                try:
                    sc = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                    row = {
                        **r,
                        **{k: float(sc[k]) for k in ("novelty", "utility", "feasibility", "faithfulness", "parsimony")},
                    }
                    # Parsimonious Breakthrough Score: rewards high novelty that is ALSO useful, buildable, and elegant
                    gate = 1.0 if (row["utility"] >= 6.0 and row["feasibility"] >= 6.0) else 0.0
                    row["breakthrough_score"] = round(
                        row["novelty"] + row["utility"] + 0.75 * row["feasibility"] + 0.75 * row["parsimony"] + 1.5 * gate,
                        2,
                    )
                    with lock:
                        scored.append(row)
                except Exception:
                    pass

        with ThreadPoolExecutor(j_workers) as ex:
            list(ex.map(score_one, refined))
        scored.sort(key=lambda x: x["breakthrough_score"], reverse=True)
        mean_p = sum(x["parsimony"] for x in scored) / max(1, len(scored))
        mean_rj = sum(x["ref_jargon"] for x in scored) / max(1, len(scored))
        print(summarize_scores(scored, f"Seeder ({style}/{mentor_mode})"), flush=True)
        print(f"  Parsimony={mean_p:.2f} | mean_seed_jargon={mean_sj:.2f} | mean_ref_jargon={mean_rj:.2f}", flush=True)
        refined = scored

    print(f"[seeder-svc] Total latency: {time.time()-t0:.1f}s", flush=True)
    return refined


def main():
    ap = argparse.ArgumentParser(description="Real-Time Zero-A-Priori-Topic First-Principles Seeder Service")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument(
        "--preset",
        choices=["bold", "clean", "fast"],
        default="bold",
        help="bold=14B v3 (blue-sky leaps), clean=14B v4 (plain-English single-principle, -91%% jargon), fast=8B v1",
    )
    ap.add_argument("--model", default=None, help="Explicit Seeder checkpoint path (overrides --preset model)")
    ap.add_argument("--load-4bit", action="store_true", help="Force 4-bit NF4 loading (auto-enabled for 14B+)")
    ap.add_argument("--bf16", action="store_true", help="Force full bf16 loading")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--oversample", type=float, default=2.0)
    ap.add_argument("--style", choices=["balanced", "frugal", "deeptech"], default=None, help="Overrides --preset style")
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--mentor-mode", choices=["grounded", "streamlined", "parsimonious", "paper"], default=None, help="Overrides --preset mentor-mode")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pdef = PRESETS[a.preset]
    model_path = a.model or default_seeder_path(a.preset)
    style = a.style or pdef["style"]
    mentor_mode = a.mentor_mode or pdef["mentor_mode"]
    print(f"[seeder-svc] Preset={a.preset} ({pdef['desc']}) | style={style} | mentor={a.mentor}/{mentor_mode}", flush=True)

    use_4bit = should_load_4bit(model_path, force_4bit=a.load_4bit, force_bf16=a.bf16)
    engine = FirstPrinciplesSeederEngine(model_path, use_dedup=not a.no_dedup, load_4bit=use_4bit)

    if a.interactive:
        print(
            f"\n=== First-Principles Seeder Interactive Service (preset={a.preset}, style={style}, mentor={a.mentor}/{mentor_mode}) ===",
            flush=True,
        )
        while True:
            try:
                q = input("\nPrompt> ").strip()
            except EOFError:
                break
            if not q or q.lower() in ("quit", "exit"):
                break
            res = run_ideation(
                engine, q, n=a.n, oversample=a.oversample, style=style,
                mentor=a.mentor, mentor_mode=mentor_mode, judge=a.judge, rank=a.rank,
            )
            for i, r in enumerate(res[:3]):
                sc = (
                    f" [N={r['novelty']:.0f} U={r['utility']:.0f} F={r['feasibility']:.0f} "
                    f"P={r['parsimony']:.0f} Faith={r['faithfulness']:.0f} | {r['style']} j={r['ref_jargon']}]"
                    if "novelty" in r
                    else f" [{r.get('style', '')}]"
                )
                print(f"\n--- TOP #{i+1}{sc} ---\n{r['text'][:700]}", flush=True)
        return

    if not a.prompt:
        ap.error("Provide --prompt or --interactive")
    res = run_ideation(
        engine, a.prompt, n=a.n, oversample=a.oversample, style=style,
        mentor=a.mentor, mentor_mode=mentor_mode, judge=a.judge, rank=a.rank,
        offload_for_local_mentor=True,
    )
    out_path = Path(a.out) if a.out else (ROUND3_DIR / "service_outputs" / f"seeder_{slugify(a.prompt)[:32]}_{int(time.time())}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in res))
    print(f"[seeder-svc] Saved {len(res)} proposals -> {out_path}\n", flush=True)
    for i, r in enumerate(res[:3]):
        sc = (
            f" [N={r['novelty']:.0f} U={r['utility']:.0f} F={r['feasibility']:.0f} "
            f"P={r['parsimony']:.0f} Faith={r['faithfulness']:.0f} | {r['style']} j={r['seed_jargon']}->{r['ref_jargon']}]"
            if "novelty" in r
            else f" [{r.get('style', '')}]"
        )
        print(f"=== TOP #{i+1}{sc} ===\nSEED: {r['seed_text'][:240].replace(chr(10), ' ')}\nREF : {r['text'][:650]}\n", flush=True)


if __name__ == "__main__":
    main()
