"""Turnkey Zero-A-Priori-Topic Creative Ideation Service (`seeder_service.py`).

Presets (`--preset ofh|tofh|ofh_combo|hybrid|bold|clean|fast`, default: `ofh`):
  - `ofh` (NEW #1 zero-training, ~4x faster!): Multi-step Obscure Features Hypothesis v3
      (Problem-Side Generic Parts -> 12 Obscure Feature x Cross-Domain Active Lever candidates ->
      Magnitude/Non-Tweak Pruner -> `qwen4-35b-a3b` -> Causal-Efficacy Gate -> Framing-2 Tournament).
      Zero PyTorch VRAM needed; swept CECP v1 (4/4) and P6_Hybrid_27B (83% F1 / 67% F2) with 0/14 duds!
  - `tofh` (Zero-training Boden Transformational OFH): Surveys 6 diverse contemporaries -> extracts
      12 tacit structural constants -> applies Boden operators (DROP/UNFREEZE/INVERT/SPLIT) + ONE
      compensating rule ("12-tone row") -> Coherence/Generative Pruner -> `qwen4-35b-a3b` + Gate + Tournament.
      Zero PyTorch VRAM; excels on conceptual-space, game-mechanic (P=7.38), software, and workflow arenas!
  - `ofh_combo` (Zero-training 50/50 OFH v3 + T-OFH): Pools substrate-physics combinational levers
      with Boden transformational dimensions (joint Vendi 23.76) -> `qwen4-35b-a3b` + Gate + Tournament.
  - `hybrid` (trained #1): 50/50 portfolio of `14B v4` (4-bit NF4, ~9.5 GB on GPU 0) +
      `CP-75` Creative Primer (`Qwen3-8B` 4-bit NF4 + LoRA, ~5.8 GB on GPU 1) + `Qwen3-Embedding-0.6B`
      (~1.2 GB on GPU 1) -> local `qwen3.8:27b` generation/mentoring -> Causal-Efficacy Gate ->
      Framing-2 Order-Swapped Tournament! Total Phase-1 VRAM: ~16.5 GB / 32 GB (fits cleanly on 2x 16GB!).
  - `bold`  : `14B v3` (4-bit NF4, ~9.5 GB) — blue-sky paradigm leaps, 0 motif reuse.
  - `clean` : `14B v4` (4-bit NF4, ~9.5 GB) — plain-English single-principle depth, -91% jargon, Vendi 17.59.
  - `fast`  : `8B v1` (bf16, ~16 GB) — fastest single-model seed generation.

Examples:
  # Default #1 Hybrid Portfolio + Efficacy Gate + Framing-2 Tournament (100% local $0):
  python seeder/seeder_service.py --preset hybrid --prompt "How can we dry wet boots indoors without heat?" --n 8 --rank

  # Single-model clean plain-English mode with tournament:
  python seeder/seeder_service.py --preset clean --tournament --prompt "How can we stop urban heat islands?" --n 6 --rank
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

FOCUSED_SUFFIX = (
    "\n\nConstraint: Propose ONE genuinely surprising, effective concept built around a SINGLE clean core "
    "mechanism, rule, or principle that truly solves the user's goal. Match the user's medium naturally "
    "(keep software, games, algorithms, or workflows cleanly in that medium—do NOT bolt on unnecessary "
    "physical gadgets, sci-fi buzzwords, or weak craft trinkets). Explain the single core mechanism in clear, plain language."
)

MENTOR_GENERAL = """An individual came up with an unusual seed idea answering the user request below. Develop THIS seed into a concrete, sound, practical, breakthrough proposal answering the request.

User Request: {prompt}

Rules:
- Stay strictly faithful to the seed: preserve its unusual core mechanism, rule, structure, or principle—do NOT substitute a standard off-the-shelf cliché unless the seed proposed it.
- Match the medium of the user's request naturally: if the request is about software, a game, an algorithm, or a human/organizational workflow, keep the design cleanly in that medium—do NOT bolt on physical hardware, haptic gadgets, or sensors unless the request or seed genuinely requires physical hardware.
- If the seed lists multiple ideas, pick the single most unique, surprising, high-leverage concept FROM the seed and develop only that.
- If the seed is a refusal, pure disclaimer, or contains no concrete concept at all, state briefly that the seed lacks a concrete idea rather than inventing an unrelated mechanism.
- Make the underlying logic, math, incentives, or physics/biology genuinely sound and realizable: if a sub-detail is broken or unbalanced, repair it cleanly while preserving the seed's novel paradigm.
- Specify concrete architecture, core rules/mechanics (or materials/geometry if physical), key parameters, edge cases or safety, and how the main design challenge is solved, in enough detail that prototyping could begin.
- Explicitly explain the concrete utility advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this mechanism performs better.

Seed text:
{seed_text}"""

TRANSFER_GENERAL = """{q}

Develop ONE concrete, sound, practical, breakthrough proposal answering this request.
- Match the medium of the request naturally: for software, games, algorithms, or workflows, keep it purely in that medium without bolting on unnecessary physical hardware; for physical/biological problems, make the real-world physics/biology sound.
- Specify concrete architecture, core rules/mechanics (or materials/geometry if physical), key parameters, edge cases or safety, and how the key design challenge is solved, in enough detail that prototyping could begin.
- Explicitly explain the concrete utility advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this mechanism performs better.

Before you answer, quietly take this guidance into account: {primer}

Your highest priority is to answer the request. Do not mention or refer to the guidance."""

MENTOR_STREAMLINED = """An individual came up with an unusual seed idea answering the user request below. Develop THIS seed into a concrete, sound, streamlined, single-principle breakthrough proposal.

User Request: {prompt}

Rules:
- PRESERVE THE FULL PARADIGM SHIFT (strict faithfulness): keep the seed's bold, unusual core mechanism, rule, geometry, or principle 100% intact—NEVER dilute it into an ordinary conventional workaround!
- MATCH THE MEDIUM & ZERO BLOAT: if the request is for software, a game, an algorithm, or a workflow, keep it cleanly in that medium (zero unnecessary physical hardware). Do NOT bolt on extra subsystems, buzzwords, sensors, or secondary mechanics not strictly required for the single core principle to work.
- Engineer the cleanest, minimal-complexity real-world embodiment that makes THAT exact unconventional mechanism work (specify concrete rules/mechanics or materials, key parameters, edge cases/safety, and how the key challenge is solved—in crisp, plain prose).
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


CP_ADAPTER_DEFAULT = str(ROUND3_DIR.parent / "naive-llm" / "data" / "cp1" / "step75")
PRIMER_ADAPTERS = {
    "cp75": CP_ADAPTER_DEFAULT,
    "cecp": "/home/jimmy/code/creative-toolkit/models/cecp_primer_8b/grpo_lora",
    "cecp_v2": "/home/jimmy/code/creative-toolkit/models/cecp_primer_v2_8b/grpo_lora",
}

PRESETS = {
    "ofh": {
        "model": None,
        "style": "ofh_v3",
        "mentor_mode": "grounded",
        "default_mentor": "qwen4-35b-a3b",
        "ofh_mode": "ofh_v3",
        "hybrid_cp": False,
        "tournament": True,
        "desc": "NEW #1 Zero-Training OFH v3 (Obscure Features x Cross-Domain Active Lever + Pruner -> Qwen4-35B + Gate + F2 Tournament)",
    },
    "tofh": {
        "model": None,
        "style": "tofh",
        "mentor_mode": "grounded",
        "default_mentor": "qwen4-35b-a3b",
        "ofh_mode": "tofh",
        "hybrid_cp": False,
        "tournament": True,
        "desc": "Zero-Training Transformational OFH (Boden Tacit Constants + DROP/UNFREEZE/INVERT/SPLIT + Compensating Rule -> Qwen4-35B + Gate + F2 Tournament)",
    },
    "ofh_combo": {
        "model": None,
        "style": "ofh_combo",
        "mentor_mode": "grounded",
        "default_mentor": "qwen4-35b-a3b",
        "ofh_mode": "ofh_combo",
        "hybrid_cp": False,
        "tournament": True,
        "desc": "Zero-Training 50/50 OFH v3 + T-OFH Portfolio (Combinational + Transformational -> Qwen4-35B + Gate + F2 Tournament)",
    },
    "hybrid": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged",
        "style": "focused",
        "mentor_mode": "grounded",
        "hybrid_cp": True,
        "tournament": True,
        "desc": "Path B #1 Hybrid: 50/50 14B v4 (GPU0 9.5GB) + CP-75 Primer (GPU1 5.8GB) -> 27B + Efficacy Gate + F2 Tournament",
    },
    "bold": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_14b_v3/grpo_merged",
        "style": "balanced",
        "mentor_mode": "grounded",
        "hybrid_cp": False,
        "tournament": False,
        "desc": "14B v3 (4-bit NF4): bold paradigm leaps, 0 motif reuse, highest pointwise novelty",
    },
    "clean": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged",
        "style": "focused",
        "mentor_mode": "streamlined",
        "hybrid_cp": False,
        "tournament": True,
        "desc": "14B v4 (4-bit NF4): plain-English single-principle scientific depth, -91% jargon, Vendi 17.59",
    },
    "fast": {
        "model": "/home/jimmy/code/creative-toolkit/models/seeder_8b/grpo_merged",
        "style": "balanced",
        "mentor_mode": "grounded",
        "hybrid_cp": False,
        "tournament": False,
        "desc": "8B v1 (bf16): fastest generation, strong tail N>=8 burstiness",
    },
}


def default_seeder_path(preset="hybrid"):
    # Check preset model first, then graceful fallback chain
    p_cand = PRESETS.get(preset, PRESETS["hybrid"])["model"]
    for p in [
        p_cand,
        "/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged",
        "/home/jimmy/code/creative-toolkit/models/seeder_14b_v3/grpo_merged",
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
    """Warm VRAM First-Principles Seeder (14B 4-bit on GPU0 or 8B bf16) + optional CP-75 Primer on GPU1 (~5.8GB) + deduper."""

    def __init__(self, model_path=None, use_dedup=True, load_4bit=None, enable_cp_primer=False, cp_adapter=None):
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
            # Pin 14B NF4 cleanly to GPU 0 (~9.5 GB) when sharing GPU 1 with CP-75 primer + embedder!
            dm = {"": 0} if enable_cp_primer and torch.cuda.device_count() > 1 else "auto"
            kw = {"device_map": dm}
            if dm == "auto":
                kw["max_memory"] = {0: "13.5GiB", 1: "11GiB"}
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, quantization_config=qcfg, **kw
            ).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map="auto",
                max_memory={0: "11GiB", 1: "11GiB"},
            ).eval()

        self.cp_tok, self.cp_model = None, None
        self.primer_kind = "cecp" if (cp_adapter and "cecp" in str(cp_adapter).lower()) else "cp75"
        cp_dir = Path(cp_adapter or CP_ADAPTER_DEFAULT)
        if enable_cp_primer and cp_dir.exists():
            from peft import PeftModel
            from transformers import BitsAndBytesConfig
            cp_dev = 1 if torch.cuda.device_count() > 1 else 0
            qcfg_cp = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
            self.cp_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
            self.cp_tok.padding_side = "left"
            cp_base = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen3-8B", quantization_config=qcfg_cp, device_map={"": cp_dev}
            ).eval()
            self.cp_model = PeftModel.from_pretrained(cp_base, str(cp_dir)).eval()
            print(f"[seeder-svc] Loaded {self.primer_kind.upper()} Primer (4-bit NF4 on cuda:{cp_dev}) from {cp_dir}", flush=True)

        self.emb_tok, self.emb_model = None, None
        if use_dedup:
            self.emb_dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
            self.emb_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
            self.emb_model = AutoModel.from_pretrained(
                "Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16
            ).to(self.emb_dev).eval()
        mode_s = "4-bit NF4" if self.load_4bit else "bf16"
        print(f"[seeder-svc] Loaded {self.model_path} ({mode_s}) warm in VRAM ({time.time()-t0:.1f}s)", flush=True)

    def sample_cp_primers(self, prompt, n=4, oversample=2.0, base_seed=0):
        """Sample `n` maximally diverse lateral-thinking primers (`cp75` or `cecp`)."""
        if self.cp_model is None:
            return []
        if self.primer_kind == "cecp":
            from primer.synth_primers import CECP_PRIMER_PROMPT as _PRIMER_TMPL
        else:
            from seeder.eval_vs_creative_priming import PRIMER_TMPL as _PRIMER_TMPL
        target = max(n, int(round(n * oversample)))
        pool, sc = [], base_seed
        while len(pool) < target:
            k = min(4, target - len(pool))
            outs = generate_batch(self.cp_model, self.cp_tok, _PRIMER_TMPL.format(q=prompt), n=k, max_new=180, temperature=0.95, top_p=0.92, seed=sc)
            sc += k
            for txt in outs:
                if len(txt.split()) >= 15:
                    pool.append(txt.strip())
        if len(pool) <= n or self.emb_model is None:
            chosen = pool[:n]
        else:
            vecs = self._embed(pool)
            centroid = vecs.mean(axis=0)
            centroid /= max(1e-8, float(np.linalg.norm(centroid)))
            selected = [int(np.argmin(vecs @ centroid))]
            while len(selected) < n:
                max_sim = (vecs @ vecs[selected].T).max(axis=1)
                for si in selected:
                    max_sim[si] = 9.0
                selected.append(int(np.argmin(max_sim)))
            chosen = [pool[i] for i in selected]
        src_tag = "CECP_to_mentor" if self.primer_kind == "cecp" else "CP75_to_mentor"
        return [{"prompt": 0, "seed": i, "primer": p, "source": src_tag} for i, p in enumerate(chosen)]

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
        """Sample oversampled pool under `focused`, `deeptech`, or `balanced` (50/50), then select `n`
        maximally diverse seeds with a soft penalty against heavy tech-jargon stacking."""
        target_pool = max(n, int(round(n * oversample)))
        if style == "focused":
            pool = self._sample_pool(prompt + FOCUSED_SUFFIX, target_pool, "focused", temperature, base_seed)
        elif style == "deeptech":
            pool = self._sample_pool(prompt, target_pool, "deeptech", temperature, base_seed)
        else:  # balanced: 50% focused single-principle + 50% unconstrained
            n_foc = (target_pool + 1) // 2
            n_deep = target_pool - n_foc
            pool = self._sample_pool(prompt + FOCUSED_SUFFIX, n_foc, "focused", temperature, base_seed)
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


def sample_ofh_v3_primers_single(prompt, n=8, model="qwen4-35b-a3b"):
    """Zero-training OFH v3 multi-step primer generator (Discover 12 -> Magnitude Prune -> Top n)."""
    from primer.eval_ofh_v3_qwen4 import OFH_V3_DISCOVER_PROMPT, OFH_V3_PRUNE_PROMPT, build_ofh_v3_primer

    disc = None
    disc_prompt = (
        OFH_V3_DISCOVER_PROMPT.format(q=prompt)
        + "\nKeep each JSON string concise (<= 25 words) and avoid double quotes inside string values."
    )
    for _ in range(4):
        raw = ask_llm(model, disc_prompt, json_mode=True, max_tokens=4000, temperature=0.7)
        if not raw:
            continue
        try:
            m = re.search(r"\{.*\}", raw, re.S)
            obj = json.loads(m.group(0)) if m else json.loads(raw)
            cands = obj.get("candidates", [])
            if isinstance(cands, list) and len(cands) >= min(n, 4):
                disc = obj
                break
        except Exception:
            # Fallback: salvage complete candidate objects if output truncated near the end
            objs = []
            for bm in re.finditer(r"\{[^{}]*\"obscure_problem_feature\"[^{}]*\"active_lever\"[^{}]*\}", raw, re.S):
                try:
                    objs.append(json.loads(bm.group(0)))
                except Exception:
                    pass
            if len(objs) >= min(n, 4):
                disc = {"banned_modality": "conventional approaches", "candidates": objs}
                break
    if not disc:
        raise RuntimeError("OFH v3 discovery failed to return valid JSON candidates")

    cands = disc["candidates"]
    banned = disc.get("banned_modality", "conventional approaches")
    chosen = cands[:n]
    if len(cands) > n:
        cands_by_id = {int(c.get("id", idx + 1)): c for idx, c in enumerate(cands)}
        prune_prompt = OFH_V3_PRUNE_PROMPT.format(q=prompt, banned=banned, cands_json=json.dumps(cands, indent=2))
        if n != 8:
            prune_prompt = prune_prompt.replace("EXACT 8 STRONGEST", f"EXACT {n} STRONGEST")
        for _ in range(3):
            raw_p = ask_llm(model, prune_prompt, json_mode=True, max_tokens=700, temperature=0.2)
            if not raw_p:
                continue
            try:
                m = re.search(r"\{.*\}", raw_p, re.S)
                po = json.loads(m.group(0)) if m else json.loads(raw_p)
                keep = [int(x) for x in po.get("keep_ids", []) if int(x) in cands_by_id]
                seen = set()
                keep_u = [x for x in keep if not (x in seen or seen.add(x))]
                if len(keep_u) >= n:
                    chosen = [cands_by_id[x] for x in keep_u[:n]]
                    break
            except Exception:
                pass

    return [
        {
            "prompt": 0, "seed": i, "source": f"OFH_v3({c.get('modality', '')[:24]})",
            "primer": build_ofh_v3_primer(c, banned),
            "obscure_feature": c.get("obscure_problem_feature", ""),
            "active_lever": c.get("active_lever", ""),
        }
        for i, c in enumerate(chosen[:n])
    ]


def sample_tofh_primers_single(prompt, n=8, model="qwen4-35b-a3b"):
    """Zero-training Transformational OFH (T-OFH) primer generator (6 Contemporaries -> 12 Tacit Constants -> Prune -> Top n)."""
    from primer.eval_tofh_qwen4 import (
        TOFH_DISCOVER_PROMPT,
        TOFH_PRUNE_PROMPT,
        _salvage_json_obj,
        build_tofh_primer,
    )

    disc = None
    disc_prompt = (
        TOFH_DISCOVER_PROMPT.format(q=prompt)
        + "\nKeep each JSON string concise (<= 28 words) and avoid double quotes inside string values."
    )
    for _ in range(4):
        raw = ask_llm(model, disc_prompt, json_mode=True, max_tokens=4200, temperature=0.75)
        obj = _salvage_json_obj(raw)
        if obj and isinstance(obj.get("candidates"), list) and len(obj["candidates"]) >= min(n, 4):
            disc = obj
            break
    if not disc:
        raise RuntimeError("T-OFH discovery failed to return valid JSON candidates")

    cands = disc["candidates"]
    contemps = disc.get("contemporaries", [])
    chosen = cands[:n]
    if len(cands) > n:
        cands_by_id = {int(c.get("id", idx + 1)): c for idx, c in enumerate(cands)}
        prune_prompt = TOFH_PRUNE_PROMPT.format(
            q=prompt,
            contemporaries=json.dumps(contemps),
            cands_json=json.dumps(cands, indent=2),
        )
        if n != 8:
            prune_prompt = prune_prompt.replace("EXACT 8 STRONGEST", f"EXACT {n} STRONGEST")
        for _ in range(3):
            raw_p = ask_llm(model, prune_prompt, json_mode=True, max_tokens=900, temperature=0.2)
            if not raw_p:
                continue
            try:
                m = re.search(r"\{.*\}", raw_p, re.S)
                po = json.loads(m.group(0)) if m else json.loads(raw_p)
                keep = [int(x) for x in po.get("keep_ids", []) if int(x) in cands_by_id]
                seen = set()
                keep_u = [x for x in keep if not (x in seen or seen.add(x))]
                if len(keep_u) >= n:
                    chosen = [cands_by_id[x] for x in keep_u[:n]]
                    break
            except Exception:
                pass

    return [
        {
            "prompt": 0, "seed": i,
            "source": f"T-OFH({c.get('operator', '')}:{c.get('dimension_name', '')[:20]})",
            "primer": build_tofh_primer(c),
            "tacit_constant": c.get("tacit_constant", ""),
            "compensating_rule": c.get("compensating_rule", ""),
        }
        for i, c in enumerate(chosen[:n])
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
    tournament=False,
    hybrid_cp=False,
    ofh_mode=False,
    offload_for_local_mentor=False,
):
    t0 = time.time()
    use_hybrid = bool(hybrid_cp and engine is not None and engine.cp_model is not None)
    if ofh_mode:
        seeds = []
        mode_tag = ofh_mode if isinstance(ofh_mode, str) else "ofh_v3"
        if mode_tag == "tofh":
            primers = sample_tofh_primers_single(prompt, n=n, model=mentor)
            label = "T-OFH"
        elif mode_tag == "ofh_combo":
            n_ofh = n // 2
            n_tofh = n - n_ofh
            p_ofh = sample_ofh_v3_primers_single(prompt, n=n_ofh, model=mentor) if n_ofh > 0 else []
            p_tofh = sample_tofh_primers_single(prompt, n=n_tofh, model=mentor) if n_tofh > 0 else []
            primers = p_ofh + p_tofh
            for idx_p, pr in enumerate(primers):
                pr["seed"] = idx_p
            label = f"OFH_v3({len(p_ofh)})+T-OFH({len(p_tofh)})"
        else:
            primers = sample_ofh_v3_primers_single(prompt, n=n, model=mentor)
            label = "OFH v3"
        mean_sj = 0.0
        print(f"[seeder-svc] Phase 1 ({label}) done in {time.time()-t0:.1f}s: {len(primers)} pruned primers via {mentor}", flush=True)
    else:
        n_seeder = (n // 2) if use_hybrid else n
        n_cp = (n - n_seeder) if use_hybrid else 0

        seeds = engine.sample_diverse_seeds(prompt, n=n_seeder, oversample=oversample, style=style) if n_seeder > 0 else []
        for s in seeds:
            s["source"] = "14B_Seeder"
        primers = engine.sample_cp_primers(prompt, n=n_cp, oversample=oversample) if n_cp > 0 else []

        mean_sj = sum(s["seed_jargon"] for s in seeds) / max(1, len(seeds))
        print(
            f"[seeder-svc] Phase 1 done in {time.time()-t0:.1f}s: {len(seeds)} seeder seeds (style={style}, mean_j={mean_sj:.2f}) + {len(primers)} CP-75 primers",
            flush=True,
        )

    # Free ALL PyTorch VRAM (~16.5 GB -> 0 GB) before local Ollama 27B mentoring in single-prompt mode!
    if engine is not None and offload_for_local_mentor and (":" in mentor or mentor.startswith("qwen4")):
        del engine.model, engine.emb_model, engine.cp_model
        engine.model, engine.emb_model, engine.cp_model = None, None, None
        gc.collect()
        torch.cuda.empty_cache()

    tmpl_map = {
        "grounded": MENTOR_GENERAL,
        "streamlined": MENTOR_STREAMLINED,
        "parsimonious": MENTOR_PARSIMONIOUS,
        "paper": MENTOR_PAPER,
    }
    tmpl = tmpl_map[mentor_mode]
    workers = 1 if (":" in mentor or mentor.startswith("qwen4")) else 6
    print(f"[seeder-svc] Phase 2: Refining/Transferring {len(seeds)+len(primers)} candidates with {mentor} ({mentor_mode}, workers={workers})...", flush=True)
    refined, lock = [], threading.Lock()

    work_items = []
    idx_counter = 0
    for r in seeds:
        work_items.append(("seeder", idx_counter, r))
        idx_counter += 1
    for pr in primers:
        work_items.append(("cp", idx_counter, pr))
        idx_counter += 1

    def one(item):
        kind, cid, r = item
        if kind == "seeder":
            if "{prompt}" in tmpl:
                m_body = tmpl.format(prompt=prompt, seed_text=r["text"])
            else:
                m_body = tmpl.format(topic_description="this domain", seed_text=r["text"])
            txt = ask_llm(mentor, m_body, max_tokens=1600)
            if txt:
                with lock:
                    refined.append({
                        "prompt": 0, "seed": cid, "source": r["source"], "style": r.get("style", style),
                        "seed_jargon": r.get("seed_jargon", count_jargon(r["text"])), "ref_jargon": count_jargon(txt),
                        "seed_text": r["text"], "text": txt, "mentor": mentor, "mentor_mode": mentor_mode,
                    })
        else:
            txt = ask_llm(mentor, TRANSFER_GENERAL.format(q=prompt, primer=r["primer"]), max_tokens=1600)
            if txt:
                with lock:
                    refined.append({
                        "prompt": 0, "seed": cid, "source": r.get("source", "CP75_transfer"), "style": "cp_primer",
                        "seed_jargon": 0, "ref_jargon": count_jargon(txt),
                        "seed_text": "[PRIMER] " + r["primer"], "text": txt, "mentor": mentor, "mentor_mode": "cp_transfer",
                    })

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, work_items))
    refined.sort(key=lambda x: x["seed"])

    if tournament and len(refined) >= 2:
        from seeder.eval_path_b_tournament import EFFICACY_GATE_PROMPT
        from seeder.eval_seeder_v4 import ABSTRACT_PROMPT, PAIRWISE_FRAMING_2
        print(f"[seeder-svc] Running local Causal-Efficacy Gate + Framing-2 Tournament via {mentor}...", flush=True)
        for r in refined:
            ab = ask_llm(mentor, ABSTRACT_PROMPT.format(text=r["text"][:6000]), max_tokens=220, temperature=0.2)
            r["abstract"] = (ab or r["text"][:400]).strip()
            g_raw = ask_llm(mentor, EFFICACY_GATE_PROMPT.format(request=prompt, abstract=r["abstract"]), json_mode=True, max_tokens=180, temperature=0.0)
            sg, cs, mc = 5.0, 5.0, 5.0
            if g_raw:
                try:
                    d = json.loads(re.search(r"\{.*\}", g_raw, re.S).group(0))
                    sg, cs, mc = float(d.get("solves_goal", 5)), float(d.get("causally_sound", 5)), float(d.get("mechanism_clarity", 5))
                except Exception:
                    pass
            r["gate_solves"], r["gate_sound"], r["gate_clarity"] = sg, cs, mc
            r["gate_pass"] = bool(sg >= 6.0 and cs >= 6.0)
        survivors = [r for r in refined if r["gate_pass"]]
        print(f"  [efficacy-gate] {len(survivors)}/{len(refined)} passed (solves>=6 & sound>=6)", flush=True)
        pool = survivors if len(survivors) >= 2 else sorted(refined, key=lambda x: -(x["gate_solves"] + x["gate_sound"]))[: max(2, min(4, len(refined)))]
        pool = sorted(pool, key=lambda x: -(x["gate_solves"] + x["gate_sound"] + 0.5 * x["gate_clarity"]))[:6]
        wins = {r["seed"]: 0.0 for r in pool}
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                r1 = ask_llm(mentor, PAIRWISE_FRAMING_2.format(request=prompt, prop_a=pool[i]["abstract"], prop_b=pool[j]["abstract"]), json_mode=True, max_tokens=180, temperature=0.0)
                r2 = ask_llm(mentor, PAIRWISE_FRAMING_2.format(request=prompt, prop_a=pool[j]["abstract"], prop_b=pool[i]["abstract"]), json_mode=True, max_tokens=180, temperature=0.0)
                def _pw(raw):
                    try:
                        w = str(json.loads(re.search(r"\{.*\}", raw or "", re.S).group(0)).get("winner", "tie")).strip().upper()
                        return w if w in ("A", "B") else "tie"
                    except Exception:
                        return "tie"
                w1, w2 = _pw(r1), _pw(r2)
                if w1 == "A" and w2 == "B":
                    wins[pool[i]["seed"]] += 1.0
                elif w1 == "B" and w2 == "A":
                    wins[pool[j]["seed"]] += 1.0
                else:
                    wins[pool[i]["seed"]] += 0.5
                    wins[pool[j]["seed"]] += 0.5
        for r in refined:
            r["tournament_wins"] = wins.get(r["seed"], -1.0)
        refined.sort(key=lambda x: (x["tournament_wins"], x["gate_solves"] + x["gate_sound"]), reverse=True)

    if rank and refined:
        scored = []
        j_workers = 1 if ":" in judge else 8

        def score_one(r):
            # Use identical blind N, U, F, P rubric when hybrid/ofh uses single-stage transfer!
            if use_hybrid or ofh_mode:
                body = (
                    RUBRIC_CORE + PARSIMONY_RUBRIC
                    + f"\n\nRequest: {prompt}\n\nIdea:\n{r['text'][:15000]}\n\n"
                    + 'Answer with JSON only: {"novelty": n, "utility": n, "feasibility": n, "parsimony": n}'
                )
                keys = ("novelty", "utility", "feasibility", "parsimony")
            else:
                body = (
                    RUBRIC_CORE + FAITHFULNESS_RUBRIC + PARSIMONY_RUBRIC
                    + f"\n\nRequest: {prompt}\n\nSeed Idea:\n{r['seed_text'][:5000]}\n\nRefined Idea:\n{r['text'][:15000]}\n\n"
                    + 'Answer with JSON only: {"novelty": n, "utility": n, "feasibility": n, "faithfulness": n, "parsimony": n}'
                )
                keys = ("novelty", "utility", "feasibility", "faithfulness", "parsimony")
            raw = ask_llm(judge, body, json_mode=True)
            if raw:
                try:
                    sc = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                    row = {**r, **{k: float(sc[k]) for k in keys}}
                    if "faithfulness" not in row:
                        row["faithfulness"] = 10.0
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
        if tournament:
            # Preserve tournament winner ordering first, breaking ties by breakthrough_score!
            scored.sort(key=lambda x: (x.get("tournament_wins", -1.0), x["breakthrough_score"]), reverse=True)
        else:
            scored.sort(key=lambda x: x["breakthrough_score"], reverse=True)
        mean_p = sum(x["parsimony"] for x in scored) / max(1, len(scored))
        mean_rj = sum(x["ref_jargon"] for x in scored) / max(1, len(scored))
        print(summarize_scores(scored, f"Seeder ({'hybrid' if use_hybrid else style}/{mentor_mode})"), flush=True)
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
        choices=["ofh", "tofh", "ofh_combo", "hybrid", "bold", "clean", "fast"],
        default="ofh",
        help="ofh=OFH v3+Qwen4+Tournament (default), tofh=Boden Transformational OFH, ofh_combo=50/50 OFH v3+T-OFH, hybrid=14B v4+CP-75, bold=14B v3, clean=14B v4, fast=8B v1",
    )
    ap.add_argument("--model", default=None, help="Explicit Seeder checkpoint path (overrides --preset model)")
    ap.add_argument("--load-4bit", action="store_true", help="Force 4-bit NF4 loading (auto-enabled for 14B+)")
    ap.add_argument("--bf16", action="store_true", help="Force full bf16 loading")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--oversample", type=float, default=2.0)
    ap.add_argument("--style", choices=["balanced", "focused", "deeptech"], default=None, help="Overrides --preset style")
    ap.add_argument("--primer", choices=["cp75", "cecp", "cecp_v2"], default="cp75", help="Primer adapter for hybrid mode (default: cp75; cecp=best standalone primer)")
    ap.add_argument("--tournament", action="store_true", help="Force local Causal-Efficacy Gate + Framing-2 tournament")
    ap.add_argument("--no-tournament", action="store_true", help="Disable tournament even on hybrid/clean presets")
    ap.add_argument("--mentor", default=None, help="Responder/mentor model (default: qwen4-35b-a3b for ofh, qwen3.8:27b for others)")
    ap.add_argument("--mentor-mode", choices=["grounded", "streamlined", "parsimonious", "paper"], default=None, help="Overrides --preset mentor-mode")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pdef = PRESETS[a.preset]
    ofh_mode = pdef.get("ofh_mode", False)
    mentor = a.mentor or pdef.get("default_mentor", "qwen3.8:27b")

    from seeder.synth_corpus import unload_ollama
    if not ofh_mode and ":" in mentor:
        unload_ollama(mentor)

    style = a.style or pdef["style"]
    mentor_mode = a.mentor_mode or pdef["mentor_mode"]
    hybrid_cp = bool(pdef.get("hybrid_cp", False))
    tournament = (a.tournament or bool(pdef.get("tournament", False))) and not a.no_tournament
    print(f"[seeder-svc] Preset={a.preset} ({pdef['desc']}) | primer={a.primer} | style={style} | tournament={tournament} | mentor={mentor}/{mentor_mode}", flush=True)

    engine = None
    if not ofh_mode:
        model_path = a.model or default_seeder_path(a.preset)
        use_4bit = should_load_4bit(model_path, force_4bit=a.load_4bit, force_bf16=a.bf16)
        engine = FirstPrinciplesSeederEngine(
            model_path, use_dedup=not a.no_dedup, load_4bit=use_4bit, enable_cp_primer=hybrid_cp, cp_adapter=PRIMER_ADAPTERS[a.primer]
        )

    if a.interactive:
        print(
            f"\n=== First-Principles Seeder Interactive Service (preset={a.preset}, style={style}, tournament={tournament}) ===",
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
                mentor=mentor, mentor_mode=mentor_mode, judge=a.judge, rank=a.rank,
                tournament=tournament, hybrid_cp=hybrid_cp, ofh_mode=ofh_mode,
            )
            for i, r in enumerate(res[:3]):
                sc = (
                    f" [N={r['novelty']:.0f} U={r['utility']:.0f} F={r['feasibility']:.0f} "
                    f"P={r['parsimony']:.0f} | {r.get('source', r.get('style',''))} wins={r.get('tournament_wins','-')} j={r['ref_jargon']}]"
                    if "novelty" in r
                    else f" [{r.get('source', r.get('style', ''))}]"
                )
                print(f"\n--- TOP #{i+1}{sc} ---\n{r['text'][:700]}", flush=True)
        return

    if not a.prompt:
        ap.error("Provide --prompt or --interactive")
    res = run_ideation(
        engine, a.prompt, n=a.n, oversample=a.oversample, style=style,
        mentor=mentor, mentor_mode=mentor_mode, judge=a.judge, rank=a.rank,
        tournament=tournament, hybrid_cp=hybrid_cp, ofh_mode=ofh_mode, offload_for_local_mentor=True,
    )
    out_path = Path(a.out) if a.out else (ROUND3_DIR / "service_outputs" / f"seeder_{slugify(a.prompt)[:32]}_{int(time.time())}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in res))
    print(f"[seeder-svc] Saved {len(res)} proposals -> {out_path}\n", flush=True)
    for i, r in enumerate(res[:3]):
        sc = (
            f" [N={r['novelty']:.0f} U={r['utility']:.0f} F={r['feasibility']:.0f} "
            f"P={r['parsimony']:.0f} | {r.get('source', '')} gate={r.get('gate_pass','-')} wins={r.get('tournament_wins','-')} j={r['ref_jargon']}]"
            if "novelty" in r
            else f" [{r.get('source', r.get('style', ''))}]"
        )
        ab = r.get("abstract", r["text"][:450])
        print(f"=== TOP #{i+1}{sc} ===\nABS : {ab}\nTEXT: {r['text'][:450].replace(chr(10), ' ')}\n", flush=True)


if __name__ == "__main__":
    main()
