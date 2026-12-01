"""Stage 1 (CECP): Synthesize ~450 Gold-Standard Cliché-Escaping, Jargon-Free Primers across 45 Balanced Arenas.

Uses local `qwen3.8:27b` ($0) on 150 balanced physical + software + algorithmic + economic/org problems
from `seeder/data_v2/problems_raw.json` (strictly `HOLDOUT_RE`-clean!).

Each primer is a crisp 2-4 sentence *process instruction* (never naming a specific product or device!) that:
  1. Explicitly names ONE hidden assumption everyone makes in the problem that can be dropped,
  2. Points the inventor toward ONE unexpected real-world physical, biological, mathematical, geometric,
     or incentive/workflow lens (with ZERO sci-fi buzzword stacking),
  3. Demands a single, causally effective mechanism that genuinely solves the core goal.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

PRIMER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = PRIMER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from seeder.seeder_service import TECH_JARGON_RE, count_jargon  # noqa: E402
from seeder.synth_corpus import HOLDOUT_RE, ollama_chat, parse_json_obj, unload_ollama  # noqa: E402
from seeder.synth_corpus_v2 import BROAD_LENSES  # noqa: E402
from seeder.synth_corpus_v4 import clean_original_prompt  # noqa: E402

# Verbatim-compatible prompt template for inference & GRPO (direct second-person guidance, process-only!)
CECP_PRIMER_PROMPT = """Someone has asked for help inventing something. You will not answer the request or name any product. Your job is to give the inventor a razor-sharp, unconventional way into the problem—like a brilliant outsider from a neighboring science who spots a hidden assumption everyone else misses.

Write two to four sentences of concrete conceptual guidance specific to this request:
1. Identify ONE hidden assumption behind the standard solutions that could be dropped or inverted.
2. Point to ONE fresh, causally real physical, biological, geometric, algorithmic, or behavioral/incentive angle to explore—using plain language (no sci-fi buzzwords, no gadget stacking).
3. Do NOT describe, name, or hint at a specific invention or product, and do NOT give generic advice like "think outside the box."

Request: {q}"""

THIRD_PARTY_RE = re.compile(
    r"\b(?:the|this|that|another|a|an)\s+(?:(?:large\s+)?language\s+|ai\s+|response\s+|target\s+)?(?:model|llm|ai|assistant|chatbot|responder)\b",
    re.I,
)
PRODUCT_LEAK_RE = re.compile(
    r"\b(?:call it|meet the|introduce the|device called|system called|product called|app called|machine called|gadget called|patent a)\b",
    re.I,
)
GENERIC_FLUFF_RE = re.compile(
    r"\b(?:think outside the box|be creative|brainstorm freely|push the boundaries|innovative solution)\b",
    re.I,
)

SYNTH_PROMPT = """You are creating training examples of world-class "Creative Primers" (short conceptual reframing prompts that steer an engineer away from standard clichés toward genuinely novel, physically/logically sound, single-principle inventions).

Arena: {arena}
User Request: {q}
Standard Clichés to Escape (do NOT echo these!): {cliches}
Three Orthogonal Inspiration Lenses (use 1 per primer as a subtle conceptual angle—NO buzzwords!):
  - Lens 0: {l0}
  - Lens 1: {l1}
  - Lens 2: {l2}

Write 3 mutually distant Creative Primers for this exact request. Each primer MUST:
- Be 2 to 4 crisp sentences (45 to 95 words), addressed directly to the inventor ("Instead of...", "Consider...", "What if you dropped the assumption that...").
- Explicitly challenge a hidden assumption underlying the clichés AND open a fresh, causally real angle (spatial, temporal, energetic, biological, geometric, informational, or incentive-based) that actually solves the user's goal.
- NEVER name or describe a concrete product/device/invention (it must stay pure framing/angle!).
- NEVER refer to "the model", "an AI", or give generic advice ("think outside the box").
- Use plain, lucid English—ZERO sci-fi buzzwords (no piezoelectric, metamaterial, nanoparticle, quantum, plasma, laser, hydrogel, graphene, etc.).

Return ONLY valid JSON:
{{
  "primers": [
    {{"lens": "{l0}", "text": "..."}},
    {{"lens": "{l1}", "text": "..."}},
    {{"lens": "{l2}", "text": "..."}}
  ]
}}"""


def is_valid_primer(text, cliche_terms=None):
    t = (text or "").strip()
    words = t.split()
    if not (35 <= len(words) <= 120):
        return False, "len"
    if THIRD_PARTY_RE.search(t):
        return False, "third_party"
    if PRODUCT_LEAK_RE.search(t):
        return False, "product_leak"
    if GENERIC_FLUFF_RE.search(t):
        return False, "generic"
    if count_jargon(t) > 0:
        return False, "jargon"
    if HOLDOUT_RE.search(t):
        return False, "holdout"
    if cliche_terms:
        hits = sum(1 for ct in cliche_terms if len(ct) >= 4 and re.search(r"\b" + re.escape(ct) + r"\b", t, re.I))
        if hits >= 2:
            return False, "cliche_echo"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8:27b")
    ap.add_argument("--per-arena", type=int, default=4)
    ap.add_argument("--out-dir", default=str(PRIMER_DIR / "data"))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "sft_primers.jsonl"

    # Load casual prompts from v4 where available, else cleaned v2 prompts (all 45 balanced arenas!)
    all_probs = json.load(open(ROUND3_DIR / "seeder/data_v2/problems_raw.json"))
    casual_map = {}
    v4_file = ROUND3_DIR / "seeder/data_v4/verified_seeds.jsonl"
    if v4_file.exists():
        for l in open(v4_file):
            if l.strip():
                r = json.loads(l)
                casual_map[r["prob_id"]] = r["casual_prompt"]

    by_arena = Counter()
    probs = []
    for p in all_probs:
        if HOLDOUT_RE.search(p["prompt"] + " " + p["arena"]):
            continue
        if by_arena[p["arena"]] < a.per_arena:
            probs.append(p)
            by_arena[p["arena"]] += 1
    if a.limit:
        probs = probs[: a.limit]

    done_pids = set()
    kept = 0
    if out_file.exists():
        for l in open(out_file):
            if l.strip():
                r = json.loads(l)
                done_pids.add(r["prob_id"])
                kept += 1

    print(f"[cecp-stage1] Synthesizing primers on {len(probs)} problems (done={len(done_pids)}, kept={kept}) via {a.model}...", flush=True)
    rng = random.Random(777)
    t0 = time.time()
    drops = Counter()

    with open(out_file, "a") as fh:
        for i, pr in enumerate(probs):
            pid = pr["id"]
            if pid in done_pids:
                continue
            q = casual_map.get(pid, clean_original_prompt(pr["prompt"]))
            cliches = pr.get("cliche_terms", [])[:8]
            l0, l1, l2 = rng.sample(BROAD_LENSES, 3)

            raw = ollama_chat(
                a.model,
                SYNTH_PROMPT.format(arena=pr["arena"], q=q, cliches=", ".join(cliches), l0=l0, l1=l1, l2=l2),
                json_mode=True,
                temperature=0.88,
                max_tokens=900,
            )
            obj = parse_json_obj(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get("primers"), list):
                drops["json_fail"] += 1
                continue

            for it in obj["primers"][:3]:
                if not isinstance(it, dict):
                    continue
                txt = str(it.get("text") or "").strip()
                ok, why = is_valid_primer(txt, cliche_terms=cliches)
                if not ok:
                    drops[why] += 1
                    continue
                row = {
                    "prob_id": pid,
                    "arena": pr["arena"],
                    "request": q,
                    "prompt": CECP_PRIMER_PROMPT.format(q=q),
                    "response": txt,
                    "lens": str(it.get("lens", "")),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                kept += 1

            done_pids.add(pid)
            if len(done_pids) % 20 == 0 or i == len(probs) - 1:
                print(
                    f"  [cecp-synth {len(done_pids):3d}/{len(probs)}] kept={kept} drops={dict(drops)} [{(time.time()-t0)/60:.1f}m]",
                    flush=True,
                )

    unload_ollama(a.model)
    print(f"CECP_STAGE1_DONE kept={kept} total_min={(time.time()-t0)/60:.1f}", flush=True)


if __name__ == "__main__":
    main()
