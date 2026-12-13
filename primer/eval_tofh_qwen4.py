"""Transformational OFH (T-OFH): Boden's Conceptual-Space Transformation x Obscure Features on Qwen4-35B-A3B.

Directly implements Margaret Boden's transformational creativity ("unexplored dimension" / Schoenberg move)
as a zero-training structural mirror to OFH v3:
  - Step 1A (Contemporary Exemplar Survey):
      List 6 genuinely diverse, respected contemporary approaches/works in the field.
  - Step 1B (Tacit Invariant Extraction):
      Compare all 6 contemporaries side-by-side to uncover 12 TACIT CONSTANTS — unspoken structural
      rules, boundaries, clocks, roles, or representation axes that ALL contemporaries silently hold fixed.
  - Step 1C (Boden Operator + Compensating Rule):
      For each tacit constant, apply an explicit transformational operator (DROP, UNFREEZE/CONTINUOUS,
      INVERT, or SPLIT/RELATIVIZE) to turn that constant into a new dimension, AND pair it with ONE
      crisp load-bearing Compensating Rule (the "12-tone row" step) that restores coherence & legibility.
  - Step 1D (Coherence & Generative-Richness Pruner):
      Audit the 12 transformations and keep the 8 strongest, rejecting shallow tweaks, incoherent chaos,
      one-joke gimmicks, or duplicate dimensions.

Evaluates BOTH:
  - Suite A: Standard 7-Prompt Benchmark (`BENCH_PROMPTS`, n=56) with identical `TRANSFER_PROMPT`
             head-to-head against cached `OFH v3 -> Q4` & `CECP v1 -> Q4` (+ Hybrid `OFH v3 + T-OFH` portfolio!).
  - Suite B: 4 Conceptual-Space Prompts (`music_paradigm`, `game_mechanic`, `code_authoring`, `stem_learning`,
             n=32/arm) comparing `T-OFH` vs `OFH v3` using a clean domain-general expansion prompt (no physical
             grounding bias) with blind `gpt-5.6-luna` pointwise + Sternlicht order-swapped pairwise (F1 & F2).
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

PRIMER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = PRIMER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from primer.eval_cecp import summarize_pointwise  # noqa: E402
from primer.eval_ofh_v2_qwen4 import generate_qwen4_proposals, vendi_cpu  # noqa: E402
from primer.eval_ofh_v3_qwen4 import generate_ofh_v3_primers  # noqa: E402
from seeder.eval_cp_transfer_27b import TRANSFER_PROMPT, judge_blind_nofaith  # noqa: E402
from seeder.eval_path_b_tournament import run_efficacy_gate, select_top2_tournament  # noqa: E402
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    build_abstracts,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402


CONCEPTUAL_PROMPTS = [
    (
        "music_paradigm",
        "Composers have pushed conventional tonal harmony and song structures to their limits. "
        "Help me invent a fundamentally new compositional paradigm or musical form that feels fresh yet deeply engaging to listeners.",
    ),
    (
        "game_mechanic",
        "Most modern action-adventure and roguelike video games feel like minor remixes of the same health-bar, loot-drop, "
        "and combat-loop formulas. Help me invent a fundamentally new core video game concept with a clean, immediately graspable mechanic.",
    ),
    (
        "code_authoring",
        "Software engineers still write, read, and review code as flat static text files in a directory tree—almost unchanged for 50 years. "
        "Help me invent a fundamentally new way to author, structure, and collaborate on software.",
    ),
    (
        "stem_learning",
        "High-school and university STEM courses still rely on lectures, textbooks, and isolated problem sets that leave most students "
        "memorizing formulas without intuition. Help me invent a fundamentally new model for learning complex technical subjects.",
    ),
]


DOMAIN_GENERAL_TRANSFER_PROMPT = """{q}

Develop ONE concrete, clean, compelling concept proposal answering this request.
- Specify the concrete structure, core rules or mechanism, user/participant experience, and how the main design challenge is solved, in enough detail that someone could immediately prototype or build it.
- Keep it clean, legible, and single-principle—avoid overwrought kitchen-sink complexity or sci-fi buzzwords.
- Explicitly explain the concrete advantage over existing standard approaches: which real limitation it overcomes, for whom, and why this paradigm works better.

Before you answer, quietly take this guidance into account: {primer}

Your highest priority is to answer the request. Do not mention or refer to the guidance."""


TOFH_DISCOVER_PROMPT = """You are applying **Transformational Obscure Features (T-OFH)**, combining Margaret Boden's theory of transformational creativity with Tony McCaffrey's Obscure Features principle.

In Boden's canonical example, Arnold Schoenberg looked across the diverse music of his contemporaries, noticed a *tacit invariant* every single one of them silently obeyed (the "home key" / tonic), unfroze that fixed constant into a new dimension (atonality), and paired it with ONE clean compensating constraint (the twelve-tone row) so the new space remained coherent and generative.

Problem:
{q}

Follow these 3 disciplined steps:

STEP 1 — Survey 6 Diverse Contemporaries:
- Name 6 genuinely different, respected existing solutions, styles, or products people already use in this domain (deliberately spanning diverse sub-approaches, not just one strawman).

STEP 2 — Extract 12 Tacit Structural Constants (The Unexplored Dimensions):
- Compare all 6 contemporaries side-by-side. Ask: *"Despite their surface differences, what unspoken rules, fixed constants, timing boundaries, role assignments, units of interaction, or representational assumptions do ALL SIX silently hold fixed?"*
- Surface **12 genuinely distinct TACIT CONSTANTS** — deep background furniture that practitioners treat as unchangeable reality rather than a dial they can turn. (Avoid shallow parameter tweaks like changing color, size, or speed.)

STEP 3 — Transform Each Constant + Add ONE Compensating Rule ("The 12-Tone Row"):
- For each of the 12 tacit constants:
  1. Apply ONE explicit Boden operator:
     - **DROP**: Remove the constraint completely.
     - **UNFREEZE**: Turn a fixed/binary constant into an active, continuous, or dynamically shifting dimension.
     - **INVERT**: Swap figure and ground, active and passive, cause and effect, or producer and consumer.
     - **SPLIT**: Break a single global shared axis (clock, space, ownership, metric) into multiple local or asymmetric axes.
  2. Identify the **exact failure mode** (chaos, confusion, fragility, or low utility) that would occur if you stopped there.
  3. Supply **ONE crisp, load-bearing COMPENSATING RULE** that restores coherence, legibility, and high practical power — making the newly opened dimension genuinely usable and generative!
- Every candidate MUST target a **different tacit constant** and stay **clean, intuitive, and single-principle** (no multi-gadget bloat or buzzwords).

Return ONLY valid JSON:
{{
  "contemporaries": ["short name 1", "short name 2", "short name 3", "short name 4", "short name 5", "short name 6"],
  "candidates": [
    {{
      "id": 1,
      "operator": "DROP | UNFREEZE | INVERT | SPLIT",
      "dimension_name": "2-4 word name of the newly opened dimension",
      "tacit_constant": "1 crisp sentence stating the hidden rule/constant ALL 6 contemporaries silently obey",
      "transformation": "1-2 crisp sentences stating how you drop/unfreeze/invert/split that constant into a new active dimension",
      "compensating_rule": "1-2 crisp sentences stating the ONE clean organizing rule that prevents chaos and makes this new space legible, practical, and powerful",
      "why_generative": "1 crisp sentence stating what valuable capability or experience becomes possible here that was structurally unreachable before"
    }}
  ]
}}
Return EXACTLY 12 distinct candidates in "candidates"."""


TOFH_PRUNE_PROMPT = """You are a sharp master designer and domain critic auditing 12 candidate conceptual-space transformations for this problem:

Problem:
{q}

Contemporaries surveyed: {contemporaries}

Candidates:
{cands_json}

Select the **EXACT 8 STRONGEST** candidate IDs to advance to full prototyping.
STRICTLY REJECT candidates that:
1. Are merely **shallow tweaks** inside the existing conceptual space rather than unfreezing a genuine tacit constant.
2. Produce **incoherent chaos or cognitive overload** — the compensating rule does NOT genuinely restore legibility, usability, or real-world workability.
3. Are **one-joke gimmicks** — clever for 10 seconds, then shallow, tedious, or inferior in real value.
4. **Duplicate** another selected candidate's underlying dimension.

Prioritize candidates that hit the sweet spot of **genuine conceptual-space transformation** (an "I can't believe everyone held that constant!" realization) AND **clean, legible, high-utility coherence** thanks to a razor-sharp compensating rule.

Return ONLY valid JSON:
{{"keep_ids": [1, 2, 3, 4, 5, 6, 7, 8], "dropped_reasons": {{"id": "brief 1-sentence reason"}}}}"""


def _salvage_json_obj(raw: str):
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    blob = m.group(0) if m else raw
    try:
        return json.loads(blob)
    except Exception:
        pass
    # Salvage truncated candidates array object-by-object
    cands = []
    for cm in re.finditer(r"\{[^{}]*\"tacit_constant\"[^{}]*\}", raw, re.S):
        try:
            cands.append(json.loads(cm.group(0)))
        except Exception:
            pass
    if cands:
        cont_m = re.search(r"\"contemporaries\"\s*:\s*(\[[^\]]*\])", raw, re.S)
        conts = []
        if cont_m:
            try:
                conts = json.loads(cont_m.group(1))
            except Exception:
                pass
        return {"contemporaries": conts, "candidates": cands}
    return None


def build_tofh_primer(cand: dict) -> str:
    op = str(cand.get("operator", "UNFREEZE")).strip()
    dim = str(cand.get("dimension_name", "")).strip()
    tacit = str(cand.get("tacit_constant", "")).strip()
    trans = str(cand.get("transformation", "")).strip()
    comp = str(cand.get("compensating_rule", "")).strip()
    why = str(cand.get("why_generative", "")).strip()
    return (
        f"Look past surface differences among existing solutions: virtually all of them silently hold this constant fixed: {tacit} "
        f"Transform the conceptual space ({op} -> {dim}): {trans} "
        f"Keep the new space coherent, immediately graspable, and practically powerful by anchoring it on this single compensating rule: {comp} "
        f"Deliver the concrete advantage this new dimension unlocks ({why}) with clean, single-principle elegance—no kitchen-sink bloat or unnecessary jargon."
    )


def generate_tofh_primers(prompts_specs, out_path: Path, model: str = "qwen4-35b-a3b", n_per_prompt: int = 8):
    out_path = Path(out_path)
    if out_path.exists():
        cached = [json.loads(l) for l in open(out_path) if l.strip()]
        if len(cached) >= len(prompts_specs) * n_per_prompt:
            print(f"[t-ofh] Loaded {len(cached)} cached primers from {out_path}", flush=True)
            return cached

    rows, logs = [], []
    log_path = out_path.with_name(out_path.stem + "_decomps.jsonl")
    for pi, pid, q in prompts_specs:
        t1 = time.time()
        disc = None
        for attempt in range(4):
            raw = ask_llm(model, TOFH_DISCOVER_PROMPT.format(q=q), json_mode=True, max_tokens=4200, temperature=0.75)
            obj = _salvage_json_obj(raw)
            if obj and isinstance(obj.get("candidates"), list) and len(obj["candidates"]) >= n_per_prompt:
                disc = obj
                break
            print(f"    [{pid}] T-OFH discover retry {attempt+1} (got {len(obj['candidates']) if obj and obj.get('candidates') else 0})", flush=True)
        if not disc:
            raise RuntimeError(f"Failed T-OFH discovery for {pid}")

        cands = disc["candidates"]
        contemps = disc.get("contemporaries", [])

        chosen = cands[:n_per_prompt]
        dropped_reasons = {}
        if len(cands) > n_per_prompt:
            cands_by_id = {int(c.get("id", idx + 1)): c for idx, c in enumerate(cands)}
            for attempt in range(3):
                raw_p = ask_llm(
                    model,
                    TOFH_PRUNE_PROMPT.format(
                        q=q,
                        contemporaries=json.dumps(contemps),
                        cands_json=json.dumps(cands, indent=2),
                    ),
                    json_mode=True,
                    max_tokens=900,
                    temperature=0.2,
                )
                if not raw_p:
                    continue
                try:
                    m = re.search(r"\{.*\}", raw_p, re.S)
                    po = json.loads(m.group(0)) if m else json.loads(raw_p)
                    keep = [int(x) for x in po.get("keep_ids", []) if int(x) in cands_by_id]
                    seen = set()
                    keep_u = [x for x in keep if not (x in seen or seen.add(x))]
                    if len(keep_u) >= n_per_prompt:
                        chosen = [cands_by_id[x] for x in keep_u[:n_per_prompt]]
                        dropped_reasons = po.get("dropped_reasons", {})
                        break
                except Exception as e:
                    print(f"    [{pid}] T-OFH prune retry {attempt+1}: {e}", flush=True)

        logs.append({
            "prompt": pi, "pid": pid, "q": q,
            "contemporaries": contemps,
            "n_raw": len(cands), "chosen": chosen,
            "dropped_reasons": dropped_reasons,
        })
        for si, cand in enumerate(chosen[:n_per_prompt]):
            pr = build_tofh_primer(cand)
            rows.append({
                "prompt": pi, "pid": pid, "seed": si, "prompt_text": q,
                "angle": f"{cand.get('operator', '')}:{cand.get('dimension_name', '')}",
                "tacit_constant": cand.get("tacit_constant", ""),
                "transformation": cand.get("transformation", ""),
                "compensating_rule": cand.get("compensating_rule", ""),
                "primer": pr,
                "jargon": count_jargon(pr),
            })
        print(
            f"  [t-ofh] {pid:18s}: {len(cands)}->{len(chosen[:n_per_prompt])} pruned in {time.time()-t1:.1f}s "
            f"(avg_words={mean(len(r['primer'].split()) for r in rows[-n_per_prompt:]):.1f}, "
            f"avg_j={mean(r['jargon'] for r in rows[-n_per_prompt:]):.2f})",
            flush=True,
        )

    with open(log_path, "w") as fh:
        for d in logs:
            fh.write(json.dumps(d) + "\n")
    with open(out_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "tofh_qwen4"))
    ap.add_argument("--mentor", default="qwen4-35b-a3b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--skip-suite-a", action="store_true")
    ap.add_argument("--skip-suite-b", action="store_true")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary = {}

    def load_abs(p):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(p) if l.strip())}

    def load_scores(p):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(p) if l.strip())}

    # =========================================================================
    # SUITE A: Standard 7-Prompt Benchmark (n=56) vs cached OFH v3 & CECP v1
    # =========================================================================
    if not a.skip_suite_a:
        print("=== SUITE A: Standard 7-Prompt Benchmark (T-OFH vs OFH v3 & CECP v1 on Qwen4) ===", flush=True)
        p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}
        specs_7p = [(i, pid, q) for i, (pid, _, _, q) in enumerate(BENCH_PROMPTS)]

        tofh_primers_7p = generate_tofh_primers(specs_7p, out_root / "tofh_primers_7p.jsonl", model=a.mentor, n_per_prompt=8)
        items_tofh_7p = [
            {
                "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"],
                "angle": r["angle"], "primer": r["primer"],
                "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"]),
            }
            for r in tofh_primers_7p
        ]
        props_tofh_7p = generate_qwen4_proposals(items_tofh_7p, out_root / "props_tofh_7p.jsonl", model=a.mentor)
        abs_tofh_7p = build_abstracts(props_tofh_7p, out_root / "abs_tofh_7p.jsonl", model=a.mentor)

        ofh3_dir = ROUND3_DIR / "results" / "ofh_v3_qwen4"
        q4_prev = ROUND3_DIR / "results" / "ofh_v2_qwen4"
        abs_ofh3_7p = load_abs(ofh3_dir / "abs_ofh3_qwen4.jsonl")
        abs_cecp_7p = load_abs(q4_prev / "abs_cecp_qwen4.jsonl")
        abs_direct_7p = load_abs(q4_prev / "abs_direct_qwen4.jsonl")

        # Efficacy Gate & Local Framing-2 Tournaments (Standalone T-OFH + Hybrid OFH3+TOFH!)
        pool_tofh = {
            f"TOFH_Q4__{r['prompt']}_{r['seed']}": {
                "uid": f"TOFH_Q4__{r['prompt']}_{r['seed']}", "src": "tofh", "prompt": r["prompt"], "seed": r["seed"],
                "abstract": abs_tofh_7p[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
            }
            for r in props_tofh_7p if (r["prompt"], r["seed"]) in abs_tofh_7p
        }
        props_ofh3_7p = [json.loads(l) for l in open(ofh3_dir / "props_ofh3_qwen4.jsonl") if l.strip()]
        pool_ofh3 = {
            f"OFH3_Q4__{r['prompt']}_{r['seed']}": {
                "uid": f"OFH3_Q4__{r['prompt']}_{r['seed']}", "src": "ofh3", "prompt": r["prompt"], "seed": r["seed"],
                "abstract": abs_ofh3_7p[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
            }
            for r in props_ofh3_7p if (r["prompt"], r["seed"]) in abs_ofh3_7p
        }

        gates_tofh = run_efficacy_gate(pool_tofh, p7_map, out_root / "gates_tofh_7p.jsonl", model=a.mentor)
        gates_ofh3 = {r["uid"]: r for r in (json.loads(l) for l in open(ofh3_dir / "gates_ofh3_q4.jsonl") if l.strip())}
        all_gates = {**gates_ofh3, **gates_tofh}

        match_cache_path = out_root / "tournament_matches_tofh.jsonl"
        match_cache = {}
        for pth in (ofh3_dir / "tournament_matches_ofh3.jsonl", match_cache_path):
            if pth.exists():
                for l in open(pth):
                    if l.strip():
                        r = json.loads(l)
                        match_cache[r["k"]] = r["v"]

        portfolios = {
            "P_TOFH_Q4_K8": lambda p: [pool_tofh[f"TOFH_Q4__{p}_{s}"] for s in range(8)],
            "P_Hybrid_OFH3_TOFH_K16": lambda p: [pool_ofh3[f"OFH3_Q4__{p}_{s}"] for s in range(8)] + [pool_tofh[f"TOFH_Q4__{p}_{s}"] for s in range(8)],
        }
        selected_a = {}
        with open(match_cache_path, "a") as mfh:
            for pname, fn in portfolios.items():
                sel, pass_tot = [], 0
                for pi in range(len(BENCH_PROMPTS)):
                    top2, npass = select_top2_tournament(fn(pi), all_gates, p7_map[pi], match_cache, mfh, model=a.mentor)
                    pass_tot += npass
                    for rank, c in enumerate(top2):
                        sel.append({**c, "rank": rank})
                selected_a[pname] = sel
                print(f"  [{pname:24s}] gate_passed={pass_tot}/{len(BENCH_PROMPTS)*len(fn(0))}, mix={dict(Counter(c['src'] for c in sel))}", flush=True)

        vendi_a = vendi_cpu({
            "TOFH->Q4": [abs_tofh_7p[(p, s)]["abstract"] for p in range(7) for s in range(8)],
            "OFH3+TOFH_joint": [abs_ofh3_7p[(p, s)]["abstract"] for p in range(7) for s in range(8)]
                             + [abs_tofh_7p[(p, s)]["abstract"] for p in range(7) for s in range(8)],
            **{pname: [c["abstract"] for c in sel] for pname, sel in selected_a.items()},
        })
        print(f"  [Suite A Vendi] TOFH->Q4={vendi_a['TOFH->Q4']} | Joint(112)={vendi_a['OFH3+TOFH_joint']} | P_TOFH={vendi_a['P_TOFH_Q4_K8']} | P_Hybrid={vendi_a['P_Hybrid_OFH3_TOFH_K16']}", flush=True)

        sc_tofh = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_tofh_7p, p7_map, out_root / "scores_tofh_7p_luna.jsonl", judge_model=a.judge)}
        sc_ofh3 = load_scores(ofh3_dir / "scores_ofh3_q4_luna.jsonl")
        sc_cecp = load_scores(q4_prev / "scores_cecp_q4_luna.jsonl")
        sc_direct = load_scores(q4_prev / "scores_direct_q4_luna.jsonl")

        pw_a_56 = {}
        for bname, babs in [("OFH3_Q4", abs_ofh3_7p), ("CECP_Q4", abs_cecp_7p), ("Direct_Q4", abs_direct_7p)]:
            for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
                res = run_order_swapped_pairwise(
                    abs_tofh_7p, babs, "TOFH_Q4", bname, p7_map,
                    out_root / f"pw_A_TOFH_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge,
                )
                pw_a_56[f"TOFH_vs_{bname}_{ftag}"] = res
                print(f"  [Suite A luna {ftag} n=56] TOFH vs {bname:9s}: {res['TOFH_Q4_win_pct_decided']:5.1f}% ({res['TOFH_Q4_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

        ofh3_sum = json.load(open(ofh3_dir / "ofh_v3_qwen4_summary.json"))

        def make_t2(sel_list):
            return {(c["prompt"], c["rank"]): {"prompt": c["prompt"], "seed": c["rank"], "abstract": c["abstract"]} for c in sel_list}

        pw_a_top2 = {}
        for aname, a_t2, bname, b_t2 in [
            ("P_TOFH_Q4_K8", make_t2(selected_a["P_TOFH_Q4_K8"]), "P_OFH3_Q4_K8", make_t2(ofh3_sum["selected"]["P_OFH3_Q4_K8"])),
            ("P_Hybrid_OFH3_TOFH_K16", make_t2(selected_a["P_Hybrid_OFH3_TOFH_K16"]), "P_OFH3_Q4_K8", make_t2(ofh3_sum["selected"]["P_OFH3_Q4_K8"])),
        ]:
            for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
                res = run_order_swapped_pairwise(
                    a_t2, b_t2, aname, bname, p7_map,
                    out_root / f"pw_A_top2_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge,
                )
                pw_a_top2[f"{aname}_vs_{bname}_{ftag}"] = res
                print(f"  [Suite A Top-2 {ftag}] {aname:24s} vs {bname}: {res[f'{aname}_win_pct_decided']:5.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

        sc_by_uid = {f"TOFH_Q4__{k[0]}_{k[1]}": r for k, r in sc_tofh.items()}
        sc_by_uid.update({f"OFH3_Q4__{k[0]}_{k[1]}": r for k, r in sc_ofh3.items()})
        pt_a = {
            "TOFH->Q4": summarize_pointwise(list(sc_tofh.values())),
            "OFH3->Q4": summarize_pointwise(list(sc_ofh3.values())),
            "CECP->Q4": summarize_pointwise(list(sc_cecp.values())),
            "UnprimedQ4": summarize_pointwise(list(sc_direct.values())),
            "Top2_TOFH": {**summarize_pointwise([sc_by_uid[c["uid"]] for c in selected_a["P_TOFH_Q4_K8"]]), "vendi": vendi_a["P_TOFH_Q4_K8"]},
            "Top2_Hybrid_OFH3_TOFH": {
                **summarize_pointwise([sc_by_uid[c["uid"]] for c in selected_a["P_Hybrid_OFH3_TOFH_K16"]]),
                "vendi": vendi_a["P_Hybrid_OFH3_TOFH_K16"],
                "mix": dict(Counter(c["src"] for c in selected_a["P_Hybrid_OFH3_TOFH_K16"])),
            },
        }
        for k, v in pt_a.items():
            print(f"  [Suite A Pointwise] {k:22s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}", flush=True)

        summary["suite_a"] = {
            "gate_rate": f"{sum(1 for g in gates_tofh.values() if g['pass'])}/{len(gates_tofh)}",
            "vendi": vendi_a,
            "pointwise": pt_a,
            "pw_56": pw_a_56,
            "pw_top2": pw_a_top2,
            "selected": selected_a,
        }

    # =========================================================================
    # SUITE B: 4 Conceptual-Space Prompts (Music, Game, Code, STEM) — T-OFH vs OFH v3
    # =========================================================================
    if not a.skip_suite_b:
        print("\n=== SUITE B: 4 Conceptual-Space Prompts (T-OFH vs OFH v3 on Qwen4, Domain-General) ===", flush=True)
        pc_map = {i: q for i, (_, q) in enumerate(CONCEPTUAL_PROMPTS)}
        specs_c = [(i, pid, q) for i, (pid, q) in enumerate(CONCEPTUAL_PROMPTS)]

        tofh_primers_c = generate_tofh_primers(specs_c, out_root / "tofh_primers_concept.jsonl", model=a.mentor, n_per_prompt=8)
        ofh3_primers_c = generate_ofh_v3_primers(specs_c, out_root / "ofh3_primers_concept.jsonl", model=a.mentor, n_per_prompt=8)

        items_tofh_c = [
            {
                "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"],
                "angle": r["angle"], "primer": r["primer"],
                "full_prompt": DOMAIN_GENERAL_TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"]),
            }
            for r in tofh_primers_c
        ]
        items_ofh3_c = [
            {
                "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"],
                "angle": r["angle"], "primer": r["primer"],
                "full_prompt": DOMAIN_GENERAL_TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"]),
            }
            for r in ofh3_primers_c
        ]

        props_tofh_c = generate_qwen4_proposals(items_tofh_c, out_root / "props_tofh_concept.jsonl", model=a.mentor)
        props_ofh3_c = generate_qwen4_proposals(items_ofh3_c, out_root / "props_ofh3_concept.jsonl", model=a.mentor)

        abs_tofh_c = build_abstracts(props_tofh_c, out_root / "abs_tofh_concept.jsonl", model=a.mentor)
        abs_ofh3_c = build_abstracts(props_ofh3_c, out_root / "abs_ofh3_concept.jsonl", model=a.mentor)

        vendi_b = vendi_cpu({
            "TOFH_concept": [abs_tofh_c[(p, s)]["abstract"] for p in range(len(CONCEPTUAL_PROMPTS)) for s in range(8)],
            "OFH3_concept": [abs_ofh3_c[(p, s)]["abstract"] for p in range(len(CONCEPTUAL_PROMPTS)) for s in range(8)],
        })
        print(f"  [Suite B Vendi n=32] T-OFH={vendi_b['TOFH_concept']} | OFH3={vendi_b['OFH3_concept']}", flush=True)

        sc_tofh_c = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_tofh_c, pc_map, out_root / "scores_tofh_concept_luna.jsonl", judge_model=a.judge)}
        sc_ofh3_c = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_ofh3_c, pc_map, out_root / "scores_ofh3_concept_luna.jsonl", judge_model=a.judge)}

        pt_b = {
            "TOFH_concept": summarize_pointwise(list(sc_tofh_c.values())),
            "OFH3_concept": summarize_pointwise(list(sc_ofh3_c.values())),
        }
        for k, v in pt_b.items():
            print(f"  [Suite B Pointwise n=32] {k:14s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/32", flush=True)

        # Per-prompt breakdown
        per_prompt_b = {}
        for pi, (pid, _) in enumerate(CONCEPTUAL_PROMPTS):
            t_rows = [sc_tofh_c[(pi, s)] for s in range(8) if (pi, s) in sc_tofh_c]
            o_rows = [sc_ofh3_c[(pi, s)] for s in range(8) if (pi, s) in sc_ofh3_c]
            per_prompt_b[pid] = {
                "TOFH": summarize_pointwise(t_rows),
                "OFH3": summarize_pointwise(o_rows),
            }
            print(
                f"    [{pid:14s}] T-OFH N={per_prompt_b[pid]['TOFH']['N']:.2f} U={per_prompt_b[pid]['TOFH']['U']:.2f} F={per_prompt_b[pid]['TOFH']['F']:.2f} P={per_prompt_b[pid]['TOFH']['P']:.2f} | "
                f"OFH3 N={per_prompt_b[pid]['OFH3']['N']:.2f} U={per_prompt_b[pid]['OFH3']['U']:.2f} F={per_prompt_b[pid]['OFH3']['F']:.2f} P={per_prompt_b[pid]['OFH3']['P']:.2f}",
                flush=True,
            )

        pw_b = {}
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                abs_tofh_c, abs_ofh3_c, "TOFH_C", "OFH3_C", pc_map,
                out_root / f"pw_B_TOFH_vs_OFH3_{ftag}_luna.jsonl", ftpl, a.judge,
            )
            pw_b[f"TOFH_vs_OFH3_{ftag}"] = res
            print(f"  [Suite B luna {ftag} n=32] T-OFH vs OFH3: {res['TOFH_C_win_pct_decided']:5.1f}% ({res['TOFH_C_win']}W-{res['OFH3_C_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

        summary["suite_b"] = {
            "vendi": vendi_b,
            "pointwise": pt_b,
            "per_prompt": per_prompt_b,
            "pw_32": pw_b,
        }

    summary["elapsed_min"] = round((time.time() - t0) / 60, 2)
    json.dump(summary, open(out_root / "tofh_qwen4_summary.json", "w"), indent=2)
    print(f"\nTOFH_QWEN4_DONE elapsed_min={summary['elapsed_min']} -> {out_root / 'tofh_qwen4_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
