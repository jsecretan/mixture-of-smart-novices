"""OFH v3: Obscure Features (Problem Side) x Cross-Domain Active Lever (Solution Side) + Magnitude Pruner on Qwen4-35B-A3B.

Directly addresses the single gap diagnosed between OFH v2 and CECP v1 on physical arenas:
  - Step 1A (OFH Problem-Side GPT + Modality Ban + Cross-Domain Lever):
      Isolates the dominant conventional modality (banning minor tweaks to it), applies McCaffrey's
      Generic Parts Technique strictly to the PROBLEM environment to unearth 12 rarely noticed
      vulnerabilities/seams/handles, and pairs each with a high-magnitude, distinct cross-domain
      lever (biochemical, acoustic, thermal/phase, fluidic, electromagnetic, mechanical, optical,
      or game-theoretic/procedural) that directly attacks that obscure feature.
  - Step 1B (Magnitude & Non-Tweak Pruner):
      Audits the 12 candidates and prunes the 4 weakest (rejecting weak/underpowered passive
      gimmicks, minor tweaks to existing products, physics errors, or duplicate modalities),
      keeping ONLY the 8 strongest, most distinct high-leverage primers.
  - Step 2-5:
      Exact same TRANSFER_PROMPT -> qwen4-35b-a3b (n=56 + 8 ebike), Core-Mechanism Abstracts,
      Causal-Efficacy Gate, Framing-2 Tournaments, CPU Vendi, and blind gpt-5.6-luna pointwise
      + Sternlicht order-swapped pairwise (F1 & F2) against cached `CECP v1 -> Q4`, `OFH v2 -> Q4`,
      `Unprimed Q4`, `CECP v1 -> 27B`, and `P6_Hybrid_27B`!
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
from primer.eval_cecp import EBIKE_PROMPT, summarize_pointwise  # noqa: E402
from primer.eval_ofh_v2_qwen4 import generate_qwen4_proposals, vendi_cpu  # noqa: E402
from seeder.eval_cp_transfer_27b import TRANSFER_PROMPT, judge_blind_nofaith  # noqa: E402
from seeder.eval_path_b_tournament import run_efficacy_gate, select_top2_tournament  # noqa: E402
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    build_abstracts,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402

OFH_V3_DISCOVER_PROMPT = """You are applying Tony McCaffrey's **Obscure Features Hypothesis (OFH)** and **Generic Parts Technique (GPT)** paired with **Cross-Domain Active Levers** to break functional fixedness AND achieve high real-world utility.

Problem:
{q}

Follow these 3 disciplined steps:

STEP 1 — Name & Ban the Conventional Modality:
- Identify the single default modality and product family people reflexively use here (e.g., mechanical scraping/bristles, standard thermal heating, genetic algorithms, talking in a circle) and the core bottleneck that limits it.
- Explicitly FORBID minor tweaks, add-ons, or passive variants of that default modality.

STEP 2 — Problem-Side Generic Parts Decomposition (GPT -> 12 Obscure Problem Features):
- Decompose ONLY the PROBLEM ITSELF (the target object, substrate, failure mechanism, biological/chemical/physical interface, ambient medium, human workflow, or information/incentive structure — NOT conventional tools!) into function-free generic sub-parts.
- Unearth **12 genuinely distinct, rarely noticed OBSCURE FEATURES** of the problem itself: hidden chemical/structural vulnerabilities, threshold transitions, boundary/interface seams, timing asymmetries, density/gradient differences, failure precursors, or incentive/information leaks.

STEP 3 — Pair Each Obscure Feature with a High-Magnitude Cross-Domain Lever:
- Unlike weak passive tricks that rely only on tiny incidental forces, pair each obscure feature with a **decisive, high-leverage mechanism** (active OR strong passive) borrowed from a **different scientific or engineering modality** (e.g., targeted biochemistry/enzymes, acoustic/mechanical resonance, phase-change/thermodynamics, fluidic shear/pressure, electromagnetic/electrostatic actuation, compliant-mechanism/snap-through geometry, optical/spectral sensing, game-theoretic/market/protocol design — adapting naturally to physical vs. algorithmic/organizational domains!).
- Every single pair must:
  (a) Use a **DIFFERENT modality** across the 12 candidates (no repeating the same lever!),
  (b) Be **clean and single-principle** (one sharp core mechanism, NOT a kitchen-sink gadget with 5 sci-fi buzzwords),
  (c) Have **sufficient physical/causal magnitude** (force, speed, selectivity, throughput, or behavioral leverage) to genuinely outperform existing approaches!

Return ONLY valid JSON:
{{
  "banned_modality": "short description of the default modality to escape",
  "root_bottleneck": "the core limitation of conventional approaches",
  "candidates": [
    {{
      "id": 1,
      "modality": "2-4 word name of the cross-domain modality",
      "obscure_problem_feature": "1-2 crisp sentences naming the rarely noticed, function-free vulnerability, seam, or property of the PROBLEM itself",
      "active_lever": "1-2 crisp sentences naming the single high-magnitude mechanism that directly exploits or attacks that obscure feature",
      "why_stronger": "1 crisp sentence stating why this beats existing approaches in real magnitude/utility"
    }}
  ]
}}
Return EXACTLY 12 distinct candidates in "candidates"."""


OFH_V3_PRUNE_PROMPT = """You are a tough, pragmatic chief engineer auditing 12 candidate Obscure-Feature × Active-Lever design directions for this problem:

Problem:
{q}

Banned conventional modality: {banned}

Candidates:
{cands_json}

Select the **EXACT 8 STRONGEST** candidate IDs to advance to full prototyping.
STRICTLY REJECT candidates that:
1. Are actually weak/underpowered passive gimmicks (e.g., tiny forces, slow trickle flows, fragile 2-second effects, or tedious user maneuvers that won't beat existing solutions in real Utility).
2. Sneak back into a minor tweak of the banned conventional modality.
3. Contain a physical/biological/logical flaw or rely on bloated multi-system complexity.
4. Duplicate another selected candidate's modality.

Prioritize candidates that hit BOTH **genuine paradigm/modality shift** AND **high real-world utility, feasibility, and single-principle elegance**.

Return ONLY valid JSON:
{{"keep_ids": [1, 2, 3, 4, 5, 6, 7, 8], "dropped_reasons": {{"id": "brief 1-sentence reason"}}}}"""


def build_ofh_v3_primer(cand: dict, banned: str) -> str:
    mod = str(cand.get("modality", "")).strip()
    obs = str(cand.get("obscure_problem_feature", "")).strip()
    lev = str(cand.get("active_lever", "")).strip()
    why = str(cand.get("why_stronger", "")).strip()
    return (
        f"Escape the conventional modality ({banned}). Anchor your design on this rarely noticed obscure feature of the "
        f"problem itself: {obs} Exploit this exact feature using a decisive {mod} lever: {lev} "
        f"Make sure the core mechanism delivers enough real-world magnitude to outperform existing approaches ({why}) "
        f"while staying clean, physically sound, and single-principle—no unnecessary buzzwords or bolted-on sub-systems."
    )


def generate_ofh_v3_primers(prompts_specs, out_path: Path, model: str = "qwen4-35b-a3b", n_per_prompt: int = 8):
    out_path = Path(out_path)
    if out_path.exists():
        cached = [json.loads(l) for l in open(out_path) if l.strip()]
        if len(cached) >= len(prompts_specs) * n_per_prompt:
            print(f"[ofh-v3] Loaded {len(cached)} cached primers from {out_path}", flush=True)
            return cached

    rows, logs = [], []
    log_path = out_path.with_name(out_path.stem + "_decomps.jsonl")
    for pi, pid, q in prompts_specs:
        t1 = time.time()
        disc = None
        for attempt in range(4):
            raw = ask_llm(model, OFH_V3_DISCOVER_PROMPT.format(q=q), json_mode=True, max_tokens=2800, temperature=0.75)
            if not raw:
                continue
            try:
                m = re.search(r"\{.*\}", raw, re.S)
                obj = json.loads(m.group(0)) if m else json.loads(raw)
                cands = obj.get("candidates", [])
                if isinstance(cands, list) and len(cands) >= n_per_prompt:
                    disc = obj
                    break
            except Exception as e:
                print(f"    [{pid}] discover retry {attempt+1}: {e}", flush=True)
        if not disc:
            raise RuntimeError(f"Failed OFH v3 discovery for {pid}")

        cands = disc["candidates"]
        banned = disc.get("banned_modality", "conventional approaches")

        # Step 1B: Magnitude & Non-Tweak Pruner (12 -> top 8)
        chosen = cands[:n_per_prompt]
        dropped_reasons = {}
        if len(cands) > n_per_prompt:
            cands_by_id = {int(c.get("id", idx + 1)): c for idx, c in enumerate(cands)}
            for attempt in range(3):
                raw_p = ask_llm(
                    model,
                    OFH_V3_PRUNE_PROMPT.format(q=q, banned=banned, cands_json=json.dumps(cands, indent=2)),
                    json_mode=True, max_tokens=700, temperature=0.2,
                )
                if not raw_p:
                    continue
                try:
                    m = re.search(r"\{.*\}", raw_p, re.S)
                    po = json.loads(m.group(0)) if m else json.loads(raw_p)
                    keep = [int(x) for x in po.get("keep_ids", []) if int(x) in cands_by_id]
                    # Deduplicate preserving order
                    seen = set()
                    keep_u = [x for x in keep if not (x in seen or seen.add(x))]
                    if len(keep_u) >= n_per_prompt:
                        chosen = [cands_by_id[x] for x in keep_u[:n_per_prompt]]
                        dropped_reasons = po.get("dropped_reasons", {})
                        break
                except Exception as e:
                    print(f"    [{pid}] prune retry {attempt+1}: {e}", flush=True)

        logs.append({"prompt": pi, "pid": pid, "q": q, "banned": banned, "n_raw": len(cands), "chosen": chosen, "dropped_reasons": dropped_reasons})
        for si, cand in enumerate(chosen[:n_per_prompt]):
            pr = build_ofh_v3_primer(cand, banned)
            rows.append({
                "prompt": pi, "pid": pid, "seed": si, "prompt_text": q,
                "angle": cand.get("modality", ""),
                "obscure_feature": cand.get("obscure_problem_feature", ""),
                "active_lever": cand.get("active_lever", ""),
                "primer": pr,
                "jargon": count_jargon(pr),
            })
        print(
            f"  [ofh-v3] {pid:18s}: {len(cands)}->8 pruned in {time.time()-t1:.1f}s "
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
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "ofh_v3_qwen4"))
    ap.add_argument("--mentor", default="qwen4-35b-a3b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}
    specs_7p = [(i, pid, q) for i, (pid, _, _, q) in enumerate(BENCH_PROMPTS)]

    # Step 1: Discover 12 & prune -> 8 OFH v3 primers per prompt
    print("=== Step 1: OFH v3 (Problem Obscure Feature x Cross-Domain Active Lever + Pruner) ===", flush=True)
    ofh3_primers = generate_ofh_v3_primers(specs_7p, out_root / "ofh_v3_primers_7p.jsonl", model=a.mentor, n_per_prompt=8)
    ofh3_ebike_p = generate_ofh_v3_primers([(0, "ebike_fires", EBIKE_PROMPT)], out_root / "ofh_v3_primers_ebike.jsonl", model=a.mentor, n_per_prompt=8)

    # Step 2: Generate ONLY OFH v3 -> Qwen4 proposals (all baselines already cached!)
    print("\n=== Step 2: Generating OFH v3 -> Qwen4-35B-A3B Proposals ===", flush=True)
    items_ofh3 = [
        {"prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"], "angle": r["angle"], "primer": r["primer"],
         "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"])}
        for r in ofh3_primers
    ]
    items_ofh3_eb = [
        {"prompt": 0, "pid": "ebike_fires", "seed": r["seed"], "angle": r["angle"], "primer": r["primer"],
         "full_prompt": TRANSFER_PROMPT.format(q=EBIKE_PROMPT, primer=r["primer"])}
        for r in ofh3_ebike_p
    ]
    props_ofh3 = generate_qwen4_proposals(items_ofh3, out_root / "props_ofh3_qwen4.jsonl", model=a.mentor)
    props_ofh3_eb = generate_qwen4_proposals(items_ofh3_eb, out_root / "props_ofh3_qwen4_ebike.jsonl", model=a.mentor)

    # Step 3: Core-Mechanism Abstracts, Causal-Efficacy Gate & Local Framing-2 Tournaments
    print("\n=== Step 3: Core-Mechanism Abstracts, Efficacy Gate & Tournaments ===", flush=True)
    abs_ofh3 = build_abstracts(props_ofh3, out_root / "abs_ofh3_qwen4.jsonl", model=a.mentor)
    abs_ofh3_eb = build_abstracts(props_ofh3_eb, out_root / "abs_ofh3_qwen4_ebike.jsonl", model=a.mentor)

    q4_prev = ROUND3_DIR / "results" / "ofh_v2_qwen4"
    cecp_27_dir = ROUND3_DIR / "results" / "cecp_eval_27b"
    pb_dir = ROUND3_DIR / "results" / "path_b_tournament_eval"

    def load_abs(p):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(p) if l.strip())}

    def load_scores(p):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(p) if l.strip())}

    abs_cecp_q4 = load_abs(q4_prev / "abs_cecp_qwen4.jsonl")
    abs_ofh2_q4 = load_abs(q4_prev / "abs_ofh2_qwen4.jsonl")
    abs_direct_q4 = load_abs(q4_prev / "abs_direct_qwen4.jsonl")
    abs_cecp_27 = load_abs(cecp_27_dir / "abs_cecp27b.jsonl")

    pool_ofh3 = {
        f"OFH3_Q4__{r['prompt']}_{r['seed']}": {
            "uid": f"OFH3_Q4__{r['prompt']}_{r['seed']}", "src": "ofh3", "prompt": r["prompt"], "seed": r["seed"],
            "abstract": abs_ofh3[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in props_ofh3 if (r["prompt"], r["seed"]) in abs_ofh3
    }
    props_cecp_q4 = [json.loads(l) for l in open(q4_prev / "props_cecp_qwen4.jsonl") if l.strip()]
    pool_cecp_q4 = {
        f"CECP_Q4__{r['prompt']}_{r['seed']}": {
            "uid": f"CECP_Q4__{r['prompt']}_{r['seed']}", "src": "cecp_q4", "prompt": r["prompt"], "seed": r["seed"],
            "abstract": abs_cecp_q4[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in props_cecp_q4 if (r["prompt"], r["seed"]) in abs_cecp_q4
    }

    gates_ofh3 = run_efficacy_gate(pool_ofh3, p7_map, out_root / "gates_ofh3_q4.jsonl", model=a.mentor)
    gates_cecp_q4 = {r["uid"]: r for r in (json.loads(l) for l in open(q4_prev / "gates_cecp_q4.jsonl") if l.strip())}
    all_gates = {**gates_cecp_q4, **gates_ofh3}

    match_cache_path = out_root / "tournament_matches_ofh3.jsonl"
    match_cache = {}
    for pth in (q4_prev / "tournament_matches_q4.jsonl", match_cache_path):
        if pth.exists():
            for l in open(pth):
                if l.strip():
                    r = json.loads(l)
                    match_cache[r["k"]] = r["v"]

    portfolios = {
        "P_OFH3_Q4_K8": lambda p: [pool_ofh3[f"OFH3_Q4__{p}_{s}"] for s in range(8)],
        "P_Hybrid_CECP_OFH3_K16": lambda p: [pool_cecp_q4[f"CECP_Q4__{p}_{s}"] for s in range(8)] + [pool_ofh3[f"OFH3_Q4__{p}_{s}"] for s in range(8)],
    }
    selected = {}
    with open(match_cache_path, "a") as mfh:
        for pname, fn in portfolios.items():
            sel, pass_tot = [], 0
            for pi in range(len(BENCH_PROMPTS)):
                top2, npass = select_top2_tournament(fn(pi), all_gates, p7_map[pi], match_cache, mfh, model=a.mentor)
                pass_tot += npass
                for rank, c in enumerate(top2):
                    sel.append({**c, "rank": rank})
            selected[pname] = sel
            print(f"  [{pname:23s}] gate_passed={pass_tot}/{len(BENCH_PROMPTS)*len(fn(0))}, mix={dict(Counter(c['src'] for c in sel))}", flush=True)

    # Step 4: Vendi Diversity (CPU, ~3s)
    print("\n=== Step 4: Computing Vendi Diversity (CPU) ===", flush=True)
    vendi_req = {
        "OFH3->Q4": [abs_ofh3[(p, s)]["abstract"] for p in range(7) for s in range(8)],
        "OFH3_ebike": [abs_ofh3_eb[(0, s)]["abstract"] for s in range(8)],
    }
    for pname, sel in selected.items():
        vendi_req[pname] = [c["abstract"] for c in sel]
    vendis = vendi_cpu(vendi_req)
    pcm_ofh3 = sum(1 for r in props_ofh3_eb if re.search(r"phase[- ]change|paraffin|\bpcm\b", r["text"], re.I))
    print(f"  Vendi (n=56): OFH3->Q4={vendis['OFH3->Q4']} | ebike Vendi={vendis['OFH3_ebike']} (PCM={pcm_ofh3}/8)", flush=True)

    # Step 5: Independent Blind gpt-5.6-luna Pointwise & Sternlicht Pairwise
    print("\n=== Step 5: Blind gpt-5.6-luna Pointwise & Sternlicht Pairwise ===", flush=True)
    sc_ofh3 = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_ofh3, p7_map, out_root / "scores_ofh3_q4_luna.jsonl", judge_model=a.judge)}
    sc_cecp_q4 = load_scores(q4_prev / "scores_cecp_q4_luna.jsonl")
    sc_ofh2_q4 = load_scores(q4_prev / "scores_ofh2_q4_luna.jsonl")
    sc_direct_q4 = load_scores(q4_prev / "scores_direct_q4_luna.jsonl")

    pointwise_56 = {
        "OFH3->Q4": summarize_pointwise(list(sc_ofh3.values())),
        "OFH2->Q4": summarize_pointwise(list(sc_ofh2_q4.values())),
        "CECP->Q4": summarize_pointwise(list(sc_cecp_q4.values())),
        "UnprimedQ4": summarize_pointwise(list(sc_direct_q4.values())),
    }
    for k, v in pointwise_56.items():
        print(f"  [Pointwise n=56] {k:11s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/56", flush=True)

    pw_56 = {}
    for bname, babs in [
        ("CECP_Q4", abs_cecp_q4),
        ("OFH2_Q4", abs_ofh2_q4),
        ("Direct_Q4", abs_direct_q4),
        ("CECP_27B", abs_cecp_27),
    ]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                abs_ofh3, babs, "OFH3_Q4", bname, p7_map, out_root / f"pw_OFH3_Q4_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_56[f"OFH3_Q4_vs_{bname}_{ftag}"] = res
            print(f"  [luna {ftag} n=56] OFH3_Q4 vs {bname:9s}: {res['OFH3_Q4_win_pct_decided']:5.1f}% ({res['OFH3_Q4_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    # Top-2 Tournament comparisons
    sc_by_uid = {f"OFH3_Q4__{k[0]}_{k[1]}": r for k, r in sc_ofh3.items()}
    sc_by_uid.update({f"CECP_Q4__{k[0]}_{k[1]}": r for k, r in sc_cecp_q4.items()})

    top2_pointwise = {}
    for pname, sel in selected.items():
        rows = [sc_by_uid[c["uid"]] for c in sel]
        top2_pointwise[pname] = {**summarize_pointwise(rows), "vendi": vendis[pname], "mix": dict(Counter(c["src"] for c in sel))}
        v = top2_pointwise[pname]
        print(f"  [Top-2 n=14] {pname:23s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/14 Vendi={v['vendi']} mix={v['mix']}", flush=True)

    q4_prev_sum = json.load(open(q4_prev / "ofh_v2_qwen4_summary.json"))
    pb_ports = json.load(open(pb_dir / "summary_path_b.json"))["portfolios"]
    pid_to_i = {pid: i for i, (pid, _, _, _) in enumerate(BENCH_PROMPTS)}

    def make_t2_new(sel_list):
        return {(c["prompt"], c["rank"]): {"prompt": c["prompt"], "seed": c["rank"], "abstract": c["abstract"]} for c in sel_list}

    def make_t2_pb(fin_list):
        return {(pid_to_i[c["pid"]], int(c["rank"]) - 1): {"prompt": pid_to_i[c["pid"]], "seed": int(c["rank"]) - 1, "abstract": c["abstract"]} for c in fin_list}

    pw_top2 = {}
    for aname, a_t2, bname, b_t2 in [
        ("P_OFH3_Q4_K8", make_t2_new(selected["P_OFH3_Q4_K8"]), "P_CECP_Q4_K8", make_t2_new(q4_prev_sum["selected"]["P_CECP_Q4_K8"])),
        ("P_OFH3_Q4_K8", make_t2_new(selected["P_OFH3_Q4_K8"]), "P_OFH2_Q4_K8", make_t2_new(q4_prev_sum["selected"]["P_OFH2_Q4_K8"])),
        ("P_OFH3_Q4_K8", make_t2_new(selected["P_OFH3_Q4_K8"]), "P_Direct_Q4_K8", make_t2_new(q4_prev_sum["selected"]["P_Direct_Q4_K8"])),
        ("P_OFH3_Q4_K8", make_t2_new(selected["P_OFH3_Q4_K8"]), "P6_Hybrid_27B", make_t2_pb(pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"])),
        ("P_Hybrid_CECP_OFH3_K16", make_t2_new(selected["P_Hybrid_CECP_OFH3_K16"]), "P6_Hybrid_27B", make_t2_pb(pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"])),
    ]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                a_t2, b_t2, aname, bname, p7_map, out_root / f"pw_top2_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_top2[f"{aname}_vs_{bname}_{ftag}"] = res
            print(f"  [Top-2 luna {ftag}] {aname:23s} vs {bname:14s}: {res[f'{aname}_win_pct_decided']:5.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    gate_rate = f"{sum(1 for g in gates_ofh3.values() if g['pass'])}/{len(gates_ofh3)}"
    print(f"\n  [Gate Pass Rate] OFH3->Q4={gate_rate} (vs OFH2->Q4=16/56, CECP->Q4=12/56)", flush=True)

    summary = {
        "gate_rate": gate_rate,
        "vendi": vendis,
        "ebike_pcm": pcm_ofh3,
        "pointwise_56": pointwise_56,
        "pw_56": pw_56,
        "top2_pointwise": top2_pointwise,
        "pw_top2": pw_top2,
        "selected": selected,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    json.dump(summary, open(out_root / "ofh_v3_qwen4_summary.json", "w"), indent=2)
    print(f"\nOFH_V3_QWEN4_DONE elapsed_min={summary['elapsed_min']} -> {out_root / 'ofh_v3_qwen4_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
