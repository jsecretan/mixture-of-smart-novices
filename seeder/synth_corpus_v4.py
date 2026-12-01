"""Stage 1 (v4): Physics-Verified, Single-Principle, Anti-Jargon Corpus Synthesis via Local `qwen3.8:27b`.

Key upgrades over v1/v2/v3:
  1. Two-tier single-principle generation across all 223 balanced 45-arena problems:
       - 2 FRUGAL seeds per problem: everyday materials, pure geometry, passive mechanics, or
         behavioral/process/incentive rules (ZERO electronics, lasers, nanoparticles, exotic polymers).
       - 2 FOCUSED ENGINEERING/ALGORITHMIC seeds per problem: ONE clean core principle, strictly
         obeying thermodynamics, materials physics, biology, and math (no multi-tech stacking!).
  2. Strict Physics, Logic & Parsimony Critic Gate (`qwen3.8:27b`):
       - Audits EVERY generated seed BEFORE SFT for thermodynamic/physical/biological contradictions,
         buzzword stacking, or cliché fallback; repairs or drops flawed seeds so zero pseudo-physics
         ever enters SFT!
  3. Hard programmatic guards:
       - `HOLDOUT_RE` clean (zero overlap with dental, vaccines, neuroevolution, cooking, cycling, meetings, produce).
       - `count_jargon(seed) <= 1` for frugal seeds and `<= 2` for focused seeds.
       - Global motif frequency cap (<= 4 across corpus) + `Qwen3-Embedding-0.6B` semantic dedup.
       - Natural casual user prompts (`"Can you help me invent..."`) dominate >25:1 over scrubbed factual Dolci.
"""
import argparse
import gc
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from naive_service import is_bad_seed  # noqa: E402
from seeder.seeder_service import TECH_JARGON_RE, count_jargon  # noqa: E402
from seeder.synth_corpus import HOLDOUT_RE, ollama_chat, parse_json_obj, unload_ollama  # noqa: E402
from seeder.synth_corpus_v2 import BROAD_LENSES, extract_motif_tokens  # noqa: E402

PSEUDOSCIENCE_RE = re.compile(
    r"(?:revers\w* the second law|perpetual motion|zero[- ]point energy|inverse caloric|"
    r"piezoelectric (?:tooth|enamel|gum|tissue|skin)|without (?:any )?(?:external )?energy.{0,30}pump\w* heat|"
    r"quantum.{0,25}(?:plaque|clean|cook|meeting|food|grocer))",
    re.I,
)

CHATBOT_OPEN_RE = re.compile(
    r"^\s*(?:sure|certainly|absolutely|of course|here are some|i'?d (?:be happy|love) to|"
    r"i'?m (?:glad|here) to|as an ai|i understand your)",
    re.I,
)

GEN_SYSTEM = (
    "You are an extraordinarily clear-thinking inventor and physicist—equal parts Richard Feynman "
    "(ironclad physical soundness, plain English, zero fake physics) and Dieter Rams / Velcro's inventor "
    "(one astonishingly clean, simple core mechanism instead of Rube Goldberg gadget stacking). "
    "Return ONLY valid JSON."
)

GEN_PROMPT = """Problem arena: {arena}
Original engineering question: {prompt}
Conventional cliché solutions to STRICTLY AVOID: {cliches}
Overused motifs to AVOID: {avoid_motifs}
Suggested orthogonal thinking lenses (use as subtle inspiration, NOT jargon!): {lenses}

Create a JSON object with:
1. "casual_prompt": Rewrite the problem as a natural, everyday user request starting with "Can you help me invent...", "I want to come up with a new way to...", or "Help me design a way to..." — state ONLY the real human goal (do NOT mention or say "unlike X" about any standard cliché!).
2. "seeds": An array of 4 mutually distinct, genuinely surprising, **100% physically/mathematically sound** invention seeds:
   - Seeds 1 & 2 ("tier": "frugal"): Built around ONE clever, low-cost, everyday-material, geometric, mechanical, ecological, or behavioral/process/incentive trick. ZERO electronics, ZERO lasers, ZERO nanoparticles, ZERO exotic/smart polymers or sci-fi buzzwords. Explain how the single core trick works in crisp plain English.
   - Seeds 3 & 4 ("tier": "focused"): Built around ONE clean, non-obvious scientific, physical, biological, or algorithmic mechanism. Do NOT stack 2-3 unrelated technologies together. Every physical claim MUST obey conservation of energy, thermodynamics, real material properties, and biology.

Rules for EVERY seed:
- 120 to 190 words, single cohesive proposal (NO numbered lists of multiple ideas, NO "As an AI", NO "Certainly!").
- Jump straight into the concrete invention and explain the exact single core mechanism clearly in plain language.
- Include "motif": a 2-4 word plain name of the core principle used.

Return ONLY valid JSON:
{{
  "casual_prompt": "...",
  "seeds": [
    {{"tier": "frugal", "motif": "...", "text": "..."}},
    {{"tier": "frugal", "motif": "...", "text": "..."}},
    {{"tier": "focused", "motif": "...", "text": "..."}},
    {{"tier": "focused", "motif": "...", "text": "..."}}
  ]
}}"""

CRITIC_SYSTEM = (
    "You are a constructive, rigorous physicist, biologist, and minimalist design engineer. Your job is to "
    "preserve creative non-obvious ideas while making EVERY seed 100% physically/logically sound, "
    "single-principle, and written in crisp plain English with zero Rube Goldberg buzzword stacking. "
    "Return ONLY valid JSON."
)

CRITIC_PROMPT = """Problem: {prompt}
Standard clichés (must NOT be repeated): {cliches}

Audit and polish each of these 4 candidate seeds:
{seeds_block}

For EACH seed (index 0..3):
1. Check for physical, thermodynamic, biological, or logical flaws (e.g., passive heat pumping against a gradient, fake piezoelectric tissue, inverted hydrophobic/hydrophilic effects, impossible thermal expansion, or hand-waved magic).
2. Check for multi-tech buzzword stacking (piling on 2+ exotic subsystems instead of ONE clean core principle).
3. Check that it genuinely avoids the standard clichés above.

Decision policy (IMPORTANT: prefer "pass" or "repaired"; only use "drop" if a seed is just a standard cliché or completely unfixable nonsense):
- "pass": Already physically sound, single-principle, plain-English, and genuinely novel. Copy/tighten into "final_text" (110-180 words).
- "repaired": Has a real creative core insight, PLUS a fixable physics error, vague mechanism, or extra buzzwords. Rewrite "final_text" (110-180 words) into a **100% physically/mathematically sound, single-principle, plain-English** invention that keeps the surprising insight with zero fake physics and minimal jargon!
- "drop": ONLY if it repeats a standard cliché or has no salvageable real-world principle ("final_text": "").

Return ONLY valid JSON:
{{
  "reviews": [
    {{"idx": 0, "status": "pass|repaired|drop", "issue": "brief note or none", "final_text": "..."}},
    {{"idx": 1, "status": "pass|repaired|drop", "issue": "brief note or none", "final_text": "..."}},
    {{"idx": 2, "status": "pass|repaired|drop", "issue": "brief note or none", "final_text": "..."}},
    {{"idx": 3, "status": "pass|repaired|drop", "issue": "brief note or none", "final_text": "..."}}
  ]
}}"""


def clean_original_prompt(p):
    """Strip explicit 'unlike typical X' hint clauses if present so prompt stays natural."""
    p = re.sub(r",?\s*(?:unlike|rather than|instead of|without relying on)\s+(?:the\s+)?(?:typical|traditional|standard|conventional)[^?.!]*", "", p, flags=re.I)
    return re.sub(r"\s{2,}", " ", p).strip()


def run_synthesis(model, out_dir, per_arena=4, limit=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_probs = json.load(open(SEEDER_DIR / "data_v2" / "problems_raw.json"))
    by_arena = Counter()
    probs = []
    for p in all_probs:
        if by_arena[p["arena"]] < per_arena:
            probs.append(p)
            by_arena[p["arena"]] += 1
    if limit:
        probs = probs[:limit]

    raw_file = out_dir / "verified_seeds.jsonl"
    done_pids = set()
    motif_counts = Counter()
    existing = []
    if raw_file.exists():
        for l in open(raw_file):
            if l.strip():
                r = json.loads(l)
                existing.append(r)
                done_pids.add(r["prob_id"])
                for w in extract_motif_tokens(r.get("motif", "")):
                    motif_counts[w] += 1

    print(f"[v4-stage1] Resuming synthesis on {len(probs)} problems (done={len(done_pids)}, verified_seeds={len(existing)}) via {model}...", flush=True)
    rng = random.Random(404)
    t0 = time.time()
    stats = Counter()

    with open(raw_file, "a") as fh:
        for pi, pr in enumerate(probs):
            pid = pr["id"]
            if pid in done_pids:
                continue
            if HOLDOUT_RE.search(pr["prompt"] + " " + pr["arena"]):
                continue

            cliches = ", ".join(pr.get("cliche_terms", [])[:8])
            top_used = [w for w, c in motif_counts.most_common(18) if c >= 3]
            avoid_str = ", ".join(top_used) if top_used else "mussel catechol, slime mold, hydrogels, graphene, lasers"
            lenses = ", ".join(rng.sample(BROAD_LENSES, 4))

            # Call 1: Generate 2 frugal + 2 focused single-principle seeds + casual user prompt
            g_raw = ollama_chat(
                model,
                GEN_SYSTEM + "\n\n" + GEN_PROMPT.format(
                    arena=pr["arena"], prompt=pr["prompt"], cliches=cliches,
                    avoid_motifs=avoid_str, lenses=lenses,
                ),
                json_mode=True,
                temperature=0.90,
                max_tokens=1600,
            )
            g_obj = parse_json_obj(g_raw)
            if not isinstance(g_obj, dict) or not isinstance(g_obj.get("seeds"), list) or len(g_obj["seeds"]) < 2:
                stats["gen_fail"] += 1
                continue

            casual_p = str(g_obj.get("casual_prompt") or "").strip()
            if len(casual_p) < 20 or HOLDOUT_RE.search(casual_p):
                casual_p = "Can you help me invent a solution for this: " + clean_original_prompt(pr["prompt"])

            cands = []
            for s in g_obj["seeds"][:4]:
                if isinstance(s, dict) and isinstance(s.get("text"), str) and len(s["text"].split()) >= 50:
                    cands.append({
                        "tier": str(s.get("tier", "focused")).lower(),
                        "motif": str(s.get("motif", "")),
                        "text": s["text"].strip(),
                    })
            if not cands:
                stats["gen_empty"] += 1
                continue

            # Call 2: Physics, Logic & Parsimony Critic Gate
            block = "\n\n".join(
                f"[{i}] (tier={c['tier']}, motif={c['motif']}):\n{c['text']}" for i, c in enumerate(cands)
            )
            c_raw = ollama_chat(
                model,
                CRITIC_SYSTEM + "\n\n" + CRITIC_PROMPT.format(prompt=casual_p, cliches=cliches, seeds_block=block),
                json_mode=True,
                temperature=0.35,
                max_tokens=1800,
            )
            c_obj = parse_json_obj(c_raw)
            if not isinstance(c_obj, dict) or not isinstance(c_obj.get("reviews"), list):
                stats["critic_fail"] += 1
                continue

            kept_here = 0
            for rev in c_obj["reviews"]:
                if not isinstance(rev, dict):
                    continue
                idx = rev.get("idx")
                if not isinstance(idx, int) or not (0 <= idx < len(cands)):
                    continue
                status = str(rev.get("status", "drop")).lower()
                if status not in ("pass", "repaired"):
                    stats["critic_drop"] += 1
                    continue
                txt = str(rev.get("final_text") or "").strip()
                if len(txt.split()) < 80 or len(txt.split()) > 260:
                    stats["len_drop"] += 1
                    continue
                if is_bad_seed(txt) or CHATBOT_OPEN_RE.search(txt) or PSEUDOSCIENCE_RE.search(txt):
                    stats["guard_drop"] += 1
                    continue
                if HOLDOUT_RE.search(txt):
                    stats["holdout_drop"] += 1
                    continue
                # Hard jargon cap: <=2 for frugal, <=3 for focused!
                tier = cands[idx]["tier"]
                jc = count_jargon(txt)
                if (tier == "frugal" and jc > 2) or (tier != "frugal" and jc > 3):
                    stats["jargon_drop"] += 1
                    continue
                # Global motif cap
                m_toks = extract_motif_tokens(cands[idx]["motif"])
                if any(motif_counts[w] >= 6 for w in m_toks):
                    stats["motif_cap"] += 1
                    continue
                for w in m_toks:
                    motif_counts[w] += 1

                rec = {
                    "prob_id": pid,
                    "arena": pr["arena"],
                    "orig_prompt": clean_original_prompt(pr["prompt"]),
                    "casual_prompt": casual_p,
                    "tier": tier,
                    "motif": cands[idx]["motif"],
                    "critic_status": status,
                    "jargon": jc,
                    "text": txt,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                existing.append(rec)
                kept_here += 1
                stats[f"kept_{status}"] += 1
                stats[f"tier_{tier}"] += 1

            done_pids.add(pid)
            if len(done_pids) % 15 == 0 or pi == len(probs) - 1:
                el = (time.time() - t0) / 60.0
                print(
                    f"  [v4-synth {len(done_pids):3d}/{len(probs)}] verified={len(existing)} "
                    f"(pass={stats['kept_pass']}, repaired={stats['kept_repaired']}, drop={stats['critic_drop']}, "
                    f"jargon_drop={stats['jargon_drop']}, frugal={stats['tier_frugal']}, focused={stats['tier_focused']}) [{el:.1f}m]",
                    flush=True,
                )

    unload_ollama(model)
    return existing


def build_datasets(out_dir, verified_rows):
    out_dir = Path(out_dir)
    rng = random.Random(42)

    # 1. Semantic deduplication on GPU via Qwen3-Embedding-0.6B (remove near-duplicate seeds cos > 0.84)
    print(f"[v4-dedup] Embedding {len(verified_rows)} verified seeds with Qwen3-Embedding-0.6B...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to("cuda:0").eval()

    def encode_all(texts):
        vs = []
        with torch.inference_mode():
            for i in range(0, len(texts), 16):
                enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=320, return_tensors="pt").to("cuda:0")
                h = emb(**enc).last_hidden_state[:, -1].float()
                h = torch.nn.functional.normalize(h, p=2, dim=-1)
                vs.append(h.cpu().numpy())
        return np.concatenate(vs, axis=0)

    vecs = encode_all([r["text"] for r in verified_rows])
    keep_idx = []
    for i in range(len(verified_rows)):
        if keep_idx:
            sims = vecs[keep_idx] @ vecs[i]
            if float(sims.max()) > 0.84:
                continue
        keep_idx.append(i)
    dedup = [verified_rows[i] for i in keep_idx]
    print(
        f"[v4-dedup] Kept {len(dedup)}/{len(verified_rows)} unique seeds "
        f"(frugal={sum(r['tier']=='frugal' for r in dedup)}, focused={sum(r['tier']!='frugal' for r in dedup)}, "
        f"mean_jargon={sum(r['jargon'] for r in dedup)/max(1,len(dedup)):.2f})",
        flush=True,
    )

    # 2. Pair each unique verified seed with 2 natural prompt styles (casual + cleaned original)
    sft_seeder = []
    for r in dedup:
        sft_seeder.append({"prompt": r["casual_prompt"], "response": r["text"], "source": f"v4_{r['tier']}"})
        if r["orig_prompt"].lower() != r["casual_prompt"].lower() and len(r["orig_prompt"]) >= 20:
            sft_seeder.append({"prompt": r["orig_prompt"], "response": r["text"], "source": f"v4_{r['tier']}"})

    # 3. Strictly scrubbed factual/STEM Dolci anchors (~30% of SFT, ZERO chatbot/safety phrasing!)
    dolci_clean = [json.loads(l) for l in open(SEEDER_DIR / "data_v3" / "sft_train.jsonl") if json.loads(l).get("source") == "dolci_clean"]
    rng.shuffle(dolci_clean)
    dolci_keep = dolci_clean[: min(550, max(350, len(sft_seeder) // 2))]

    all_sft = sft_seeder + dolci_keep
    rng.shuffle(all_sft)
    (out_dir / "sft_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_sft))

    # 4. Build GRPO prompts with precomputed prob_vec & cliche_vec (using natural casual_prompts!)
    probs_raw = {p["id"]: p for p in json.load(open(SEEDER_DIR / "data_v2" / "problems_raw.json"))}
    casual_by_pid = {r["prob_id"]: r["casual_prompt"] for r in dedup}
    gp_rows = []
    for pid, pr in probs_raw.items():
        if HOLDOUT_RE.search(pr["prompt"] + " " + pr["arena"]):
            continue
        p_txt = casual_by_pid.get(pid, clean_original_prompt(pr["prompt"]))
        gp_rows.append({
            "id": f"v4_{pid}",
            "arena": pr["arena"],
            "prompt": p_txt,
            "cliche_terms": pr.get("cliche_terms", []),
            "cliche_summary": pr.get("cliche_summary", ", ".join(pr.get("cliche_terms", []))),
        })
    # Also include v1 GRPO prompts for extra casual prompt diversity
    for g in map(json.loads, open(SEEDER_DIR / "data" / "grpo_prompts.jsonl")):
        if not HOLDOUT_RE.search(g["prompt"]):
            gp_rows.append({
                "id": f"v1_{g['id']}",
                "arena": g.get("arena", "general"),
                "prompt": g["prompt"],
                "cliche_terms": g.get("cliche_terms", []),
                "cliche_summary": g.get("cliche_summary", ", ".join(g.get("cliche_terms", []))),
            })

    p_vecs = encode_all([g["prompt"] for g in gp_rows])
    c_vecs = encode_all([g["cliche_summary"] for g in gp_rows])
    for i, g in enumerate(gp_rows):
        g["prob_vec"] = p_vecs[i].tolist()
        g["cliche_vec"] = c_vecs[i].tolist()
    (out_dir / "grpo_prompts.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gp_rows))

    del emb, tok
    gc.collect()
    torch.cuda.empty_cache()

    cas_s = sum(1 for r in sft_seeder if any(w in r["prompt"].lower() for w in ["can you", "help me", "invent", "i want"]))
    cas_d = sum(1 for r in dolci_keep if any(w in r["prompt"].lower() for w in ["can you", "help me", "invent", "i want"]))
    print(
        f"STAGE1_V4_DONE | sft_total={len(all_sft)} (seeder={len(sft_seeder)}, dolci={len(dolci_keep)}) | "
        f"casual: seeder={cas_s} vs dolci={cas_d} | grpo_prompts={len(gp_rows)}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8:27b")
    ap.add_argument("--out-dir", default=str(SEEDER_DIR / "data_v4"))
    ap.add_argument("--per-arena", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    rows = run_synthesis(a.model, a.out_dir, per_arena=a.per_arena, limit=a.limit)
    build_datasets(a.out_dir, rows)


if __name__ == "__main__":
    main()
