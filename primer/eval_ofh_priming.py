"""Zero-Training Multi-Step Obscure Features Hypothesis (OFH) Creative Priming vs. Trained CECP v1, CP-75, 14B v4, & Path B Hybrid.

Faithfully implements Tony McCaffrey's Obscure Features Hypothesis (OFH) & Generic Parts Technique (GPT)
(McCaffrey 2012, Psychological Science; McCaffrey & Spector 2018, AI EDAM) as a zero-training multi-step
primer plugged into the EXACT SAME `TRANSFER_PROMPT` -> `qwen3.8:27b` pipeline as `CECP v1` and `CP-75`:

  Step 1 (Problem Isolation + Generic Parts Decomposition):
    Given ONLY the problem prompt, decompose objects, surfaces, ambient media, energy flows, and interfaces
    already present in the problem environment into function-free generic sub-parts ("Can it be broken down
    further?" + "Does this label imply a use?"), then enumerate 8 distinct OBSCURE FEATURES across 8 categories
    of McCaffrey's Feature-Type Taxonomy.
  Step 2 (Creative-Priming Integration):
    Convert each obscure feature into a concise ~60-word creative primer and feed it into the IDENTICAL
    `TRANSFER_PROMPT` -> `qwen3.8:27b` responder (n=56 on the 7-prompt benchmark + n=8 on `ebike_fires`).
  Step 3 (100% Apples-to-Apples Evaluation):
    3-sentence de-jargonized Core-Mechanism Abstracts, Causal-Efficacy Gate, Framing-2 Tournaments
    (`P_OFH8`, `P_H8_OFH`, `P_H16_OFH`), Qwen3-Embedding-0.6B Vendi diversity, PCM-escape check, and
    independent blind `gpt-5.6-luna` pointwise (N, U, F, P) + Sternlicht order-swapped pairwise (F1 & F2)
    directly against cached `CECP v1 -> 27B`, `CP-75 -> 27B`, `Unprimed 27B`, `14B v4 -> 27B`, and `P6_Hybrid`!
"""
import argparse
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

PRIMER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = PRIMER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from primer.eval_cecp import EBIKE_PROMPT, summarize_pointwise  # noqa: E402
from seeder.eval_cp_transfer_27b import (  # noqa: E402
    TRANSFER_PROMPT,
    compute_vendi_on_abstracts,
    judge_blind_nofaith,
)
from seeder.eval_path_b_tournament import (  # noqa: E402
    run_efficacy_gate,
    select_top2_tournament,
    vendi_of_texts,
)
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    build_abstracts,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402

OFH_DECOMP_PROMPT = """You are applying cognitive scientist Tony McCaffrey's **Obscure Features Hypothesis (OFH)** and **Generic Parts Technique (GPT)** to prepare creative primers for a design problem.

Problem:
{q}

Follow these two steps strictly:

STEP 1 — Problem Isolation & Generic Parts Decomposition (GPT):
- Focus ONLY on objects, materials, surfaces, interfaces, ambient media, energy flows, byproducts, human motions, or structural rules ALREADY PRESENT in this problem environment.
- Do NOT mention or rely on standard commercial products or textbook solutions for this problem.
- For every relevant entity, apply McCaffrey's two Generic Parts Technique questions:
  (a) "Can this be decomposed further into smaller sub-parts, layers, boundaries, or material properties?"
  (b) "Does my name/description imply a conventional use? If yes, strip the functional label down to raw function-free material, geometry, state, or dynamic properties" (just as "candle wick" becomes "braided cotton string").

STEP 2 — List 8 Genuinely Distinct OBSCURE FEATURES (one from each category of McCaffrey's feature taxonomy):
1. sub_part_micro_geometry: A hidden sub-part, crevice, layer, edge, pore, or geometric curvature already in the problem.
2. material_chemical_property: An overlooked physical, chemical, thermal, phase, solubility, or elastic property of an existing material/substance.
3. ambient_energy_motion: Ambient motion, pressure, gravity, airflow, body movement, heat gradient, or vibration already occurring in the setting.
4. byproduct_failure_inversion: Something normally treated as the nuisance, waste, byproduct, or failure signal itself that can be inverted into an active tool.
5. boundary_interfacial_dynamics: A surface-tension, capillary, friction-asymmetry, adhesion/peeling, or boundary-resonance effect at a contact interface.
6. temporal_sequence_asymmetry: An overlooked timing window, delay, cyclic state change, or before/after asymmetry in how the problem unfolds.
7. passive_local_feedback: A natural self-limiting threshold, passive coupling, or local physical/informational cue already tied to the problem state.
8. structural_reconfiguration: A way to fold, invert, sacrifice, subdivide, or swap tension/compression/roles among existing elements.

Return ONLY valid JSON with this exact schema:
{{
  "problem_entities": ["function-free generic breakdown of key entities in the problem"],
  "features": [
    {{
      "category": "sub_part_micro_geometry",
      "generic_part": "function-free description of the part/element (no implied-use labels)",
      "obscure_feature": "1-2 crisp sentences naming the specific rarely noticed physical, material, geometric, or structural property",
      "interaction_hook": "1 crisp sentence describing the direct functional interaction or leverage point this obscure feature enables (do NOT write a full design—only the interaction seed)"
    }}
  ]
}}
Ensure the "features" array contains EXACTLY 8 distinct items, one per category above, grounded in real physics/reality (no sci-fi buzzwords, no exotic unrelated hardware)."""


def build_ofh_primer_text(feat: dict) -> str:
    """Distill one OFH obscure feature into a ~60-word creative primer matching CECP/CP-75 style."""
    cat = feat.get("category", "obscure_feature").replace("_", " ")
    gpart = str(feat.get("generic_part", "")).strip().rstrip(".")
    obs = str(feat.get("obscure_feature", "")).strip()
    hook = str(feat.get("interaction_hook", "")).strip()
    return (
        f"Start from this rarely noticed, function-free element already present in the problem: {gpart}. "
        f"Focus specifically on its obscure {cat} property: {obs} "
        f"Build a single, concrete, parsimonious interaction around this exact feature ({hook})—strip away "
        f"conventional product categories and avoid piling on unrelated exotic hardware or jargon."
    )


def generate_ofh_primers(prompts_specs, out_path: Path, model: str = "qwen3.8:27b", n_per_prompt: int = 8):
    out_path = Path(out_path)
    if out_path.exists():
        cached = [json.loads(l) for l in open(out_path) if l.strip()]
        if len(cached) >= len(prompts_specs) * n_per_prompt:
            print(f"[ofh-primers] Loaded {len(cached)} cached OFH primers from {out_path}", flush=True)
            return cached

    rows = []
    decomp_path = out_path.with_name(out_path.stem + "_decomps.jsonl")
    decomps = []
    for pi, pid, q in prompts_specs:
        print(f"  [ofh-decomp] Isolating problem & extracting 8 obscure features for {pid}...", flush=True)
        parsed = None
        for attempt in range(4):
            raw = ask_llm(model, OFH_DECOMP_PROMPT.format(q=q), json_mode=True, max_tokens=2000, temperature=0.7)
            if not raw:
                continue
            try:
                m = re.search(r"\{.*\}", raw, re.S)
                obj = json.loads(m.group(0)) if m else json.loads(raw)
                feats = obj.get("features", [])
                if isinstance(feats, list) and len(feats) >= n_per_prompt:
                    parsed = obj
                    break
            except Exception as e:
                print(f"    parse retry {attempt+1}: {e}", flush=True)
        if not parsed:
            raise RuntimeError(f"Failed OFH decomposition for {pid}")
        decomps.append({"prompt": pi, "pid": pid, "q": q, **parsed})
        for si, feat in enumerate(parsed["features"][:n_per_prompt]):
            pr = build_ofh_primer_text(feat)
            rows.append({
                "prompt": pi,
                "pid": pid,
                "seed": si,
                "prompt_text": q,
                "category": feat.get("category", ""),
                "generic_part": feat.get("generic_part", ""),
                "obscure_feature": feat.get("obscure_feature", ""),
                "primer": pr,
                "jargon": count_jargon(pr),
            })
        print(
            f"    -> {pid}: 8 obscure features extracted (avg_words={mean(len(r['primer'].split()) for r in rows[-n_per_prompt:]):.1f}, "
            f"avg_j={mean(r['jargon'] for r in rows[-n_per_prompt:]):.2f})",
            flush=True,
        )

    with open(decomp_path, "w") as fh:
        for d in decomps:
            fh.write(json.dumps(d) + "\n")
    with open(out_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return rows


def generate_ollama_proposals_parallel(items, out_path, model="qwen3.8:27b", workers=2):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [it for it in items if (it["prompt"], it["seed"]) not in done]
    if todo:
        print(f"  [gen:{model}] Generating {len(todo)}/{len(items)} full proposals (workers={workers}) -> {out_path.name}...", flush=True)
    lock = threading.Lock()
    cnt = [0]
    with open(out_path, "a") as fh:
        def one(it):
            txt = ask_llm(model, it["full_prompt"], max_tokens=1600, temperature=0.8)
            if txt:
                row = {
                    "prompt": it["prompt"],
                    "pid": it["pid"],
                    "seed": it["seed"],
                    "category": it.get("category", ""),
                    "primer": it.get("primer", ""),
                    "text": txt,
                    "jargon": count_jargon(txt),
                }
                with lock:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    done[(it["prompt"], it["seed"])] = row
                    cnt[0] += 1
                    if cnt[0] % 8 == 0 or cnt[0] == len(todo):
                        print(f"    generated {cnt[0]}/{len(todo)}", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
    return sorted(done.values(), key=lambda x: (x["prompt"], x["seed"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "ofh_priming_27b"))
    ap.add_argument("--mentor", default="qwen3.8:27b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}

    # Step 1: Generate zero-training OFH primers (7-prompt benchmark + ebike_fires)
    print("=== Step 1: Multi-Step OFH Problem Isolation & Generic Parts Decomposition ===", flush=True)
    specs_7p = [(i, pid, q) for i, (pid, _, _, q) in enumerate(BENCH_PROMPTS)]
    ofh_primers = generate_ofh_primers(specs_7p, out_root / "ofh_primers_7p.jsonl", model=a.mentor, n_per_prompt=8)
    ebike_primers = generate_ofh_primers([(0, "ebike_fires", EBIKE_PROMPT)], out_root / "ofh_primers_ebike.jsonl", model=a.mentor, n_per_prompt=8)

    # Step 2: Generate 56 + 8 full proposals via IDENTICAL TRANSFER_PROMPT -> qwen3.8:27b
    print("\n=== Step 2: Generating OFH -> qwen3.8:27b Proposals (Exact TRANSFER_PROMPT) ===", flush=True)
    ofh_items = [
        {
            "prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"],
            "category": r["category"], "primer": r["primer"],
            "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"]),
        }
        for r in ofh_primers
    ]
    ebike_items = [
        {
            "prompt": 0, "pid": "ebike_fires", "seed": r["seed"],
            "category": r["category"], "primer": r["primer"],
            "full_prompt": TRANSFER_PROMPT.format(q=EBIKE_PROMPT, primer=r["primer"]),
        }
        for r in ebike_primers
    ]
    ofh_props = generate_ollama_proposals_parallel(ofh_items, out_root / "ofh_27b_proposals.jsonl", model=a.mentor, workers=a.workers)
    ebike_props = generate_ollama_proposals_parallel(ebike_items, out_root / "ofh_27b_ebike.jsonl", model=a.mentor, workers=a.workers)

    # Step 3: Core-Mechanism Abstracts, Causal-Efficacy Gate, & Local Framing-2 Tournaments
    print("\n=== Step 3: Core-Mechanism Abstracts, Efficacy Gate & Tournaments ===", flush=True)
    ofh_abs = build_abstracts(ofh_props, out_root / "abs_ofh27b.jsonl", model=a.mentor)
    ebike_abs = build_abstracts(ebike_props, out_root / "abs_ofh27b_ebike.jsonl", model=a.mentor)

    cecp_dir = ROUND3_DIR / "results" / "cecp_eval_27b"
    cp_dir = ROUND3_DIR / "results" / "cp75_transfer_27b_vs_v4"
    pb_dir = ROUND3_DIR / "results" / "path_b_tournament_eval"

    def load_abs(path):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(path) if l.strip())}

    def load_scores(path):
        return {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(path) if l.strip())}

    cecp_abs = load_abs(cecp_dir / "abs_cecp27b.jsonl")
    cp_abs = load_abs(cp_dir / "sternlicht_pairwise" / "abs_cp75_27b.jsonl")
    dir_abs = load_abs(cp_dir / "sternlicht_pairwise" / "abs_unprimed_27b.jsonl")
    v4_abs = load_abs(ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise/abs_14b_v4.jsonl")

    ofh_pool = {
        f"OFH_to_27B__{r['prompt']}_{r['seed']}": {
            "uid": f"OFH_to_27B__{r['prompt']}_{r['seed']}", "src": "ofh", "prompt": r["prompt"], "seed": r["seed"],
            "abstract": ofh_abs[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in ofh_props if (r["prompt"], r["seed"]) in ofh_abs
    }
    ofh_gates = run_efficacy_gate(ofh_pool, p7_map, out_root / "ofh_efficacy_gates.jsonl", model=a.mentor)
    base_gates = {r["uid"]: r for r in (json.loads(l) for l in open(pb_dir / "efficacy_gates_q38.jsonl") if l.strip())}
    cecp_gates = {r["uid"]: r for r in (json.loads(l) for l in open(cecp_dir / "cecp_efficacy_gates.jsonl") if l.strip())}
    all_gates = {**base_gates, **cecp_gates, **ofh_gates}

    v4_props = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v4_eval/seeder14b_v4_grpo_7prompt/ref_q38_grnd_56.jsonl") if l.strip()]
    v4_pool = {
        f"14B_v4_to_27B__{r['prompt']}_{r['seed']}": {
            "uid": f"14B_v4_to_27B__{r['prompt']}_{r['seed']}", "src": "v4", "prompt": r["prompt"], "seed": r["seed"],
            "abstract": v4_abs[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
        }
        for r in v4_props if (r["prompt"], r["seed"]) in v4_abs
    }

    match_cache_path = out_root / "local_tournament_matches.jsonl"
    match_cache = {}
    for pth in (pb_dir / "tournament_cache_q38.jsonl", match_cache_path):
        if pth.exists():
            for l in open(pth):
                if l.strip():
                    r = json.loads(l)
                    match_cache[r["k"]] = r["v"]

    portfolios = {
        "P_OFH8": lambda p: [ofh_pool[f"OFH_to_27B__{p}_{s}"] for s in range(8)],
        "P_H8_OFH": lambda p: [v4_pool[f"14B_v4_to_27B__{p}_{s}"] for s in range(4)] + [ofh_pool[f"OFH_to_27B__{p}_{s}"] for s in range(4)],
        "P_H16_OFH": lambda p: [v4_pool[f"14B_v4_to_27B__{p}_{s}"] for s in range(8)] + [ofh_pool[f"OFH_to_27B__{p}_{s}"] for s in range(8)],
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
            print(f"  [{pname}] gate_passed={pass_tot}/{len(BENCH_PROMPTS)*len(fn(0))}, mix={dict(Counter(c['src'] for c in sel))}", flush=True)

    # Free Ollama VRAM before loading Qwen3-Embedding-0.6B!
    unload_ollama(a.mentor)

    # Step 4: Final Abstract Vendi Diversity (n=56, ebike_fires n=8, Top-2 n=14)
    print("\n=== Step 4: Final Abstract Vendi Diversity (Qwen3-Embedding-0.6B) ===", flush=True)
    vendi_56 = compute_vendi_on_abstracts({
        "OFH->27B": ofh_abs,
        "CECP->27B": cecp_abs,
        "CP75->27B": cp_abs,
        "Unprimed27B": dir_abs,
        "14Bv4->27B": v4_abs,
    })
    vendi_ebike = vendi_of_texts([ebike_abs[(0, s)]["abstract"] for s in range(8)])
    vendi_top2 = {pname: vendi_of_texts([c["abstract"] for c in sel]) for pname, sel in selected.items()}
    pcm_hits = sum(1 for r in ebike_props if re.search(r"phase[- ]change|paraffin|\bpcm\b", r["text"], re.I))
    print(f"  Vendi (n=56): {vendi_56}", flush=True)
    print(f"  Vendi (ebike_fires, n=8): {vendi_ebike} (PCM hits={pcm_hits}/8)", flush=True)
    print(f"  Vendi (Top-2 n=14): {vendi_top2}", flush=True)

    # Step 5: Independent Blind gpt-5.6-luna Pointwise & Sternlicht Order-Swapped Pairwise
    print("\n=== Step 5: Blind gpt-5.6-luna Pointwise & Sternlicht Pairwise ===", flush=True)
    ofh_sc_list = judge_blind_nofaith(ofh_props, p7_map, out_root / "scores_ofh27b_luna.jsonl", judge_model=a.judge)
    ofh_sc = {(r["prompt"], r["seed"]): r for r in ofh_sc_list}
    cecp_sc = load_scores(cecp_dir / "scores_cecp27b_luna.jsonl")
    cp_sc = load_scores(cp_dir / "judge_blind_CP75_to_27B.jsonl")
    dir_sc = load_scores(cp_dir / "judge_blind_Unprimed_27B.jsonl")
    v4_sc = load_scores(cp_dir / "judge_blind_14B_v4_to_27B.jsonl")

    pointwise_56 = {
        "OFH->27B": summarize_pointwise(list(ofh_sc.values())),
        "CECP->27B": summarize_pointwise(list(cecp_sc.values())),
        "CP75->27B": summarize_pointwise(list(cp_sc.values())),
        "Unprimed27B": summarize_pointwise(list(dir_sc.values())),
        "14Bv4->27B": summarize_pointwise(list(v4_sc.values())),
    }
    for k, v in pointwise_56.items():
        print(f"  [Pointwise n=56] {k:12s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/{v['n']} Vendi={vendi_56[k]}", flush=True)

    pw_luna_56 = {}
    for bname, babs in [("cecp_27b", cecp_abs), ("cp75_27b", cp_abs), ("direct_27b", dir_abs), ("v4_27b", v4_abs)]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                ofh_abs, babs, "OFH", bname, p7_map, out_root / f"pw_ofh_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_luna_56[f"ofh_vs_{bname}_{ftag}"] = res
            print(f"  [gpt-5.6-luna {ftag}] OFH vs {bname:10s}: {res['OFH_win_pct_decided']:.1f}% ({res['OFH_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    # Top-2 Tournament comparisons vs P_CECP8, P2_CP75_27B_K8, P4_Hybrid_v4_CP_K8, P6_Hybrid_v4_CP_K16!
    pb_summary = json.load(open(pb_dir / "summary_path_b.json"))
    pb_ports = pb_summary["portfolios"]
    cecp_summary = json.load(open(cecp_dir / "cecp_eval_summary.json"))
    pid_to_i = {pid: i for i, (pid, _, _, _) in enumerate(BENCH_PROMPTS)}

    def make_top2_abs_new(sel_list):
        return {(c["prompt"], c["rank"]): {"prompt": c["prompt"], "seed": c["rank"], "abstract": c["abstract"]} for c in sel_list}

    def make_top2_abs_pb(fin_list):
        return {(pid_to_i[c["pid"]], int(c["rank"]) - 1): {"prompt": pid_to_i[c["pid"]], "seed": int(c["rank"]) - 1, "abstract": c["abstract"]} for c in fin_list}

    sc_by_uid = {}
    for k, r in ofh_sc.items():
        sc_by_uid[f"OFH_to_27B__{k[0]}_{k[1]}"] = r
    for k, r in v4_sc.items():
        sc_by_uid[f"14B_v4_to_27B__{k[0]}_{k[1]}"] = r

    top2_pointwise = {}
    for pname, sel in selected.items():
        rows = [sc_by_uid[c["uid"]] for c in sel]
        top2_pointwise[pname] = {**summarize_pointwise(rows), "vendi": vendi_top2[pname], "mix": dict(Counter(c["src"] for c in sel))}
        v = top2_pointwise[pname]
        print(f"  [Top-2 n=14] {pname:12s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/14 Vendi={v['vendi']} mix={v['mix']}", flush=True)

    pw_top2 = {}
    top2_pairs = [
        ("P_OFH8", make_top2_abs_new(selected["P_OFH8"]), "P_CECP8", make_top2_abs_new(cecp_summary["selected"]["P_CECP8"])),
        ("P_OFH8", make_top2_abs_new(selected["P_OFH8"]), "P2_CP75_27B_K8", make_top2_abs_pb(pb_ports["P2_CP75_27B_K8"]["finalists"])),
        ("P_H8_OFH", make_top2_abs_new(selected["P_H8_OFH"]), "P4_Hybrid_v4_CP_K8", make_top2_abs_pb(pb_ports["P4_Hybrid_v4_CP_K8"]["finalists"])),
        ("P_H16_OFH", make_top2_abs_new(selected["P_H16_OFH"]), "P6_Hybrid_v4_CP_K16", make_top2_abs_pb(pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"])),
    ]
    for aname, a_abs_t2, bname, b_abs_t2 in top2_pairs:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                a_abs_t2, b_abs_t2, aname, bname, p7_map, out_root / f"pw_top2_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_top2[f"{aname}_vs_{bname}_{ftag}"] = res
            print(f"  [Top-2 gpt-5.6-luna {ftag}] {aname} vs {bname}: {res[f'{aname}_win_pct_decided']:.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    gate_rates = {
        "OFH->27B": f"{sum(1 for g in ofh_gates.values() if g['pass'])}/{len(ofh_gates)}",
        "CECP->27B": f"{sum(1 for g in cecp_gates.values() if g['pass'])}/{len(cecp_gates)}",
        "CP75->27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('CP75_to_27B__') and g['pass'])}/56",
        "14Bv4->27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('14B_v4_to_27B__') and g['pass'])}/56",
        "Unprimed27B": f"{sum(1 for u, g in base_gates.items() if u.startswith('Unprimed_27B__') and g['pass'])}/56",
    }
    print(f"\n  [Causal-Efficacy Gate Pass Rates] {gate_rates}", flush=True)

    summary = {
        "vendi_56": vendi_56,
        "vendi_ebike": vendi_ebike,
        "ebike_pcm_hits": pcm_hits,
        "gate_rates": gate_rates,
        "pointwise_56": pointwise_56,
        "pw_luna_56": pw_luna_56,
        "top2_pointwise": top2_pointwise,
        "pw_top2": pw_top2,
        "selected": selected,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    json.dump(summary, open(out_root / "ofh_eval_summary.json", "w"), indent=2)
    print(f"\nOFH_EVAL_DONE elapsed_min={summary['elapsed_min']} -> {out_root / 'ofh_eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
