"""OFH v2 (Obscure Features + BrainSwarming Meet-in-the-Middle) on Fast `Qwen4-35B-A3B` (~100 tok/s).

Apples-to-apples 7-Prompt Benchmark (n=56) + `ebike_fires` (n=8) comparing all 3 arms on `qwen4-35b-a3b`:
  1. Unprimed Qwen4       : DIRECT_PROMPT -> qwen4-35b-a3b
  2. CECP v1 -> Qwen4     : Cached trained CECP v1 primers -> TRANSFER_PROMPT -> qwen4-35b-a3b
  3. OFH v2 -> Qwen4      : Zero-training OFH v2 (Domain-Adaptive GPT + BrainSwarming bottleneck matching) -> TRANSFER_PROMPT -> qwen4-35b-a3b

Plus direct cross-comparison against our cached `qwen3.8:27b` baselines (`OFH v1 -> 27B`, `CECP v1 -> 27B`,
and our #1 champion `P6_Hybrid_v4_CP_K16`) on blind `gpt-5.6-luna` pointwise + Sternlicht order-swapped pairwise (F1 & F2)!
"""
import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

PRIMER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = PRIMER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from primer.eval_cecp import EBIKE_PROMPT, summarize_pointwise  # noqa: E402
from seeder.eval_cp_transfer_27b import DIRECT_PROMPT, TRANSFER_PROMPT, judge_blind_nofaith  # noqa: E402
from seeder.eval_path_b_tournament import run_efficacy_gate, select_top2_tournament  # noqa: E402
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    build_abstracts,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402

OFH_V2_BRAINSWARM_PROMPT = """You are applying cognitive scientist Tony McCaffrey's **Obscure Features Hypothesis (OFH)**, **Generic Parts Technique (GPT)**, and **BrainSwarming (top-down goal meets bottom-up obscure features)** to generate high-utility creative primers for a design problem.

Problem:
{q}

Execute these three disciplined steps strictly:

STEP 1 — Top-Down Root Bottlenecks (BrainSwarming Top Half):
- Identify the 2-3 core structural, physical, biological, or procedural bottlenecks that cause conventional solutions to fail or fall short on THIS specific problem.

STEP 2 — Domain-Adaptive Generic Parts Decomposition (GPT, Bottom Half):
- Stay strictly inside the real elements ALREADY PRESENT in this problem's actual domain:
  * If it is a physical/biological problem: decompose the real surfaces, materials, interfaces, ambient energy/motion, forces, chemical/phase states, or waste/byproducts present.
  * If it is a software, algorithmic, workflow, or organizational problem: decompose the real information flows, timing windows, roles, incentives, state transitions, artifacts, error signals, or decision rules present (do NOT force irrelevant physical contraptions onto non-physical problems!).
- Strip functional labels ("Does this label imply a standard use? If yes, describe only its raw function-free structure, property, or dynamic"). Never cite commercial products or standard textbook solutions.

STEP 3 — Meet-in-the-Middle Selection (Top 8 High-Leverage Obscure Features):
- Internally consider ~12-15 genuinely distinct obscure features across different angles (hidden sub-part/structure, overlooked material/state property, ambient energy/activity already occurring, byproduct/failure-signal inversion, boundary/interface dynamic, timing/sequence asymmetry, passive local feedback/threshold, role/architecture swap).
- PRUNE any gimmicky, fragile, short-lived, or low-utility angles. Keep ONLY the **8 strongest, genuinely distinct obscure features** where a bottom-up obscure feature directly solves one of your Step 1 root bottlenecks with real, practical leverage!

Return ONLY valid JSON:
{{
  "bottlenecks": ["root bottleneck 1", "root bottleneck 2"],
  "features": [
    {{
      "angle": "short 2-4 word label of the feature type",
      "generic_element": "function-free description of the element actually present in THIS problem",
      "obscure_feature": "1-2 crisp sentences naming the rarely noticed property/behavior of that element",
      "target_bottleneck": "the specific Step 1 bottleneck this feature overcomes",
      "interaction_hook": "1 crisp sentence explaining the direct, practical interaction that gives a real advantage over existing approaches"
    }}
  ]
}}
Ensure "features" has EXACTLY 8 distinct, high-leverage, domain-authentic items with zero sci-fi buzzwords."""


def build_ofh_v2_primer(feat: dict) -> str:
    elem = str(feat.get("generic_element", "")).strip().rstrip(".")
    obs = str(feat.get("obscure_feature", "")).strip()
    bn = str(feat.get("target_bottleneck", "")).strip().rstrip(".")
    hook = str(feat.get("interaction_hook", "")).strip()
    return (
        f"Target this root bottleneck: {bn}. Start strictly from this overlooked, function-free element already present "
        f"in the problem: {elem}. Leverage its obscure property: {obs} "
        f"Construct one concrete, practical, parsimonious interaction around this exact feature ({hook}) that delivers "
        f"a clear real-world advantage without falling back on conventional products or piling on exotic hardware."
    )


def generate_ofh_v2_primers(prompts_specs, out_path: Path, model: str = "qwen4-35b-a3b", n_per_prompt: int = 8):
    out_path = Path(out_path)
    if out_path.exists():
        cached = [json.loads(l) for l in open(out_path) if l.strip()]
        if len(cached) >= len(prompts_specs) * n_per_prompt:
            print(f"[ofh-v2] Loaded {len(cached)} cached primers from {out_path}", flush=True)
            return cached

    rows, decomps = [], []
    decomp_path = out_path.with_name(out_path.stem + "_decomps.jsonl")
    for pi, pid, q in prompts_specs:
        t1 = time.time()
        parsed = None
        for attempt in range(4):
            raw = ask_llm(model, OFH_V2_BRAINSWARM_PROMPT.format(q=q), json_mode=True, max_tokens=2200, temperature=0.7)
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
                print(f"    [{pid}] parse retry {attempt+1}: {e}", flush=True)
        if not parsed:
            raise RuntimeError(f"Failed OFH v2 decomposition for {pid}")
        decomps.append({"prompt": pi, "pid": pid, "q": q, **parsed})
        for si, feat in enumerate(parsed["features"][:n_per_prompt]):
            pr = build_ofh_v2_primer(feat)
            rows.append({
                "prompt": pi, "pid": pid, "seed": si, "prompt_text": q,
                "angle": feat.get("angle", ""),
                "generic_element": feat.get("generic_element", ""),
                "obscure_feature": feat.get("obscure_feature", ""),
                "primer": pr,
                "jargon": count_jargon(pr),
            })
        print(
            f"  [ofh-v2] {pid:18s}: 8 features in {time.time()-t1:.1f}s "
            f"(avg_words={mean(len(r['primer'].split()) for r in rows[-n_per_prompt:]):.1f}, "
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


def generate_qwen4_proposals(items, out_path: Path, model: str = "qwen4-35b-a3b"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[(r["prompt"], r["seed"])] = r
    todo = [it for it in items if (it["prompt"], it["seed"]) not in done]
    t1 = time.time()
    if todo:
        print(f"  [gen:{model}] Generating {len(todo)}/{len(items)} proposals -> {out_path.name}...", flush=True)
    with open(out_path, "a") as fh:
        for i, it in enumerate(todo):
            txt = ask_llm(model, it["full_prompt"], max_tokens=1200, temperature=0.8)
            if txt:
                row = {
                    "prompt": it["prompt"], "pid": it["pid"], "seed": it["seed"],
                    "angle": it.get("angle", ""), "primer": it.get("primer", ""),
                    "text": txt, "jargon": count_jargon(txt),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[(it["prompt"], it["seed"])] = row
            if (i + 1) % 14 == 0 or (i + 1) == len(todo):
                print(f"    generated {i+1}/{len(todo)} ({time.time()-t1:.1f}s)", flush=True)
    return sorted(done.values(), key=lambda x: (x["prompt"], x["seed"]))


def vendi_cpu(texts_by_key: dict[str, list[str]]) -> dict[str, float]:
    """Compute Qwen3-Embedding-0.6B Vendi on CPU (~4s) so qwen4.service stays hot in VRAM."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float32).to("cpu").eval()
    out = {}
    with torch.inference_mode():
        for k, texts in texts_by_key.items():
            vecs = []
            for i in range(0, len(texts), 16):
                enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=256, return_tensors="pt")
                h = emb(**enc).last_hidden_state[:, -1].float()
                vecs.append(F.normalize(h, p=2, dim=-1).numpy())
            vecs = np.concatenate(vecs, axis=0)
            K = (vecs @ vecs.T) / len(vecs)
            ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
            out[k] = round(float(math.exp(-float(np.sum(ev * np.log(ev))))), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "ofh_v2_qwen4"))
    ap.add_argument("--mentor", default="qwen4-35b-a3b")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    a = ap.parse_args()

    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}
    specs_7p = [(i, pid, q) for i, (pid, _, _, q) in enumerate(BENCH_PROMPTS)]

    # Step 1: Generate zero-training OFH v2 BrainSwarming primers via fast Qwen4
    print("=== Step 1: OFH v2 (Domain-Adaptive GPT + BrainSwarming) Primers on Qwen4-35B-A3B ===", flush=True)
    ofh2_primers = generate_ofh_v2_primers(specs_7p, out_root / "ofh_v2_primers_7p.jsonl", model=a.mentor, n_per_prompt=8)
    ofh2_ebike_p = generate_ofh_v2_primers([(0, "ebike_fires", EBIKE_PROMPT)], out_root / "ofh_v2_primers_ebike.jsonl", model=a.mentor, n_per_prompt=8)

    # Load cached CECP v1 primers (exact same primers used on 27B!)
    cecp_dir = ROUND3_DIR / "results" / "cecp_eval_27b"
    cecp_primers = [json.loads(l) for l in open(cecp_dir / "cecp_primers_7p.jsonl") if l.strip()]
    cecp_ebike_p = [json.loads(l) for l in open(cecp_dir / "cecp_primers_ebike.jsonl") if l.strip()]

    # Step 2: Generate all 3 arms apples-to-apples on Qwen4-35B-A3B (~100 tok/s!)
    print("\n=== Step 2: Generating Proposals on Fast Qwen4-35B-A3B (OFH v2, CECP v1, Unprimed) ===", flush=True)
    items_ofh2 = [
        {"prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"], "angle": r["angle"], "primer": r["primer"],
         "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"])}
        for r in ofh2_primers
    ]
    items_ofh2_eb = [
        {"prompt": 0, "pid": "ebike_fires", "seed": r["seed"], "angle": r["angle"], "primer": r["primer"],
         "full_prompt": TRANSFER_PROMPT.format(q=EBIKE_PROMPT, primer=r["primer"])}
        for r in ofh2_ebike_p
    ]
    items_cecp = [
        {"prompt": r["prompt"], "pid": r["pid"], "seed": r["seed"], "primer": r["primer"],
         "full_prompt": TRANSFER_PROMPT.format(q=r["prompt_text"], primer=r["primer"])}
        for r in cecp_primers
    ]
    items_cecp_eb = [
        {"prompt": 0, "pid": "ebike_fires", "seed": r["seed"], "primer": r["primer"],
         "full_prompt": TRANSFER_PROMPT.format(q=EBIKE_PROMPT, primer=r["primer"])}
        for r in cecp_ebike_p
    ]
    items_direct = [
        {"prompt": pi, "pid": pid, "seed": si, "primer": "", "full_prompt": DIRECT_PROMPT.format(q=q)}
        for pi, pid, q in specs_7p for si in range(8)
    ]

    props_ofh2 = generate_qwen4_proposals(items_ofh2, out_root / "props_ofh2_qwen4.jsonl", model=a.mentor)
    props_ofh2_eb = generate_qwen4_proposals(items_ofh2_eb, out_root / "props_ofh2_qwen4_ebike.jsonl", model=a.mentor)
    props_cecp = generate_qwen4_proposals(items_cecp, out_root / "props_cecp_qwen4.jsonl", model=a.mentor)
    props_cecp_eb = generate_qwen4_proposals(items_cecp_eb, out_root / "props_cecp_qwen4_ebike.jsonl", model=a.mentor)
    props_direct = generate_qwen4_proposals(items_direct, out_root / "props_direct_qwen4.jsonl", model=a.mentor)

    # Step 3: Core-Mechanism Abstracts + Causal-Efficacy Gate + Local Framing-2 Tournaments (all on fast Qwen4!)
    print("\n=== Step 3: Core-Mechanism Abstracts, Efficacy Gate & Tournaments (Qwen4-35B-A3B) ===", flush=True)
    abs_ofh2 = build_abstracts(props_ofh2, out_root / "abs_ofh2_qwen4.jsonl", model=a.mentor)
    abs_ofh2_eb = build_abstracts(props_ofh2_eb, out_root / "abs_ofh2_qwen4_ebike.jsonl", model=a.mentor)
    abs_cecp = build_abstracts(props_cecp, out_root / "abs_cecp_qwen4.jsonl", model=a.mentor)
    abs_cecp_eb = build_abstracts(props_cecp_eb, out_root / "abs_cecp_qwen4_ebike.jsonl", model=a.mentor)
    abs_direct = build_abstracts(props_direct, out_root / "abs_direct_qwen4.jsonl", model=a.mentor)

    def make_pool(props, abs_m, prefix, src):
        return {
            f"{prefix}__{r['prompt']}_{r['seed']}": {
                "uid": f"{prefix}__{r['prompt']}_{r['seed']}", "src": src, "prompt": r["prompt"], "seed": r["seed"],
                "abstract": abs_m[(r["prompt"], r["seed"])]["abstract"], "jargon": count_jargon(r["text"]),
            }
            for r in props if (r["prompt"], r["seed"]) in abs_m
        }

    pool_ofh2 = make_pool(props_ofh2, abs_ofh2, "OFH2_Q4", "ofh2")
    pool_cecp = make_pool(props_cecp, abs_cecp, "CECP_Q4", "cecp_q4")
    pool_direct = make_pool(props_direct, abs_direct, "DIRECT_Q4", "direct_q4")

    # Also load 14B v4 pool so we can test Hybrid(14B v4 + OFH v2 -> Qwen4) vs P6_Hybrid!
    v4_abs = {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise/abs_14b_v4.jsonl") if l.strip())}
    v4_props = [json.loads(l) for l in open(ROUND3_DIR / "results/seeder_14b_v4_eval/seeder14b_v4_grpo_7prompt/ref_q38_grnd_56.jsonl") if l.strip()]
    pool_v4 = make_pool(v4_props, v4_abs, "14B_v4_to_27B", "v4")

    gates_ofh2 = run_efficacy_gate(pool_ofh2, p7_map, out_root / "gates_ofh2_q4.jsonl", model=a.mentor)
    gates_cecp = run_efficacy_gate(pool_cecp, p7_map, out_root / "gates_cecp_q4.jsonl", model=a.mentor)
    gates_direct = run_efficacy_gate(pool_direct, p7_map, out_root / "gates_direct_q4.jsonl", model=a.mentor)
    pb_dir = ROUND3_DIR / "results" / "path_b_tournament_eval"
    base_gates = {r["uid"]: r for r in (json.loads(l) for l in open(pb_dir / "efficacy_gates_q38.jsonl") if l.strip())}
    all_gates = {**base_gates, **gates_ofh2, **gates_cecp, **gates_direct}

    match_cache_path = out_root / "tournament_matches_q4.jsonl"
    match_cache = {}
    if match_cache_path.exists():
        for l in open(match_cache_path):
            if l.strip():
                r = json.loads(l)
                match_cache[r["k"]] = r["v"]

    portfolios = {
        "P_OFH2_Q4_K8": lambda p: [pool_ofh2[f"OFH2_Q4__{p}_{s}"] for s in range(8)],
        "P_CECP_Q4_K8": lambda p: [pool_cecp[f"CECP_Q4__{p}_{s}"] for s in range(8)],
        "P_Direct_Q4_K8": lambda p: [pool_direct[f"DIRECT_Q4__{p}_{s}"] for s in range(8)],
        "P_Hybrid_CECP_OFH2_K16": lambda p: [pool_cecp[f"CECP_Q4__{p}_{s}"] for s in range(8)] + [pool_ofh2[f"OFH2_Q4__{p}_{s}"] for s in range(8)],
        "P_Hybrid_v4_OFH2_K16": lambda p: [pool_v4[f"14B_v4_to_27B__{p}_{s}"] for s in range(8)] + [pool_ofh2[f"OFH2_Q4__{p}_{s}"] for s in range(8)],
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

    # Step 4: Vendi Diversity on CPU (~4s, qwen4.service stays hot!)
    print("\n=== Step 4: Computing Final Abstract Vendi Diversity (CPU) ===", flush=True)
    vendi_req = {
        "OFH2->Q4": [abs_ofh2[(p, s)]["abstract"] for p in range(7) for s in range(8)],
        "CECP->Q4": [abs_cecp[(p, s)]["abstract"] for p in range(7) for s in range(8)],
        "UnprimedQ4": [abs_direct[(p, s)]["abstract"] for p in range(7) for s in range(8)],
        "OFH2_ebike": [abs_ofh2_eb[(0, s)]["abstract"] for s in range(8)],
        "CECP_ebike": [abs_cecp_eb[(0, s)]["abstract"] for s in range(8)],
    }
    for pname, sel in selected.items():
        vendi_req[pname] = [c["abstract"] for c in sel]
    vendis = vendi_cpu(vendi_req)
    pcm_ofh2 = sum(1 for r in props_ofh2_eb if re.search(r"phase[- ]change|paraffin|\bpcm\b", r["text"], re.I))
    pcm_cecp = sum(1 for r in props_cecp_eb if re.search(r"phase[- ]change|paraffin|\bpcm\b", r["text"], re.I))
    print(f"  Vendi (n=56): OFH2->Q4={vendis['OFH2->Q4']} | CECP->Q4={vendis['CECP->Q4']} | UnprimedQ4={vendis['UnprimedQ4']}", flush=True)
    print(f"  ebike_fires: OFH2 Vendi={vendis['OFH2_ebike']} (PCM={pcm_ofh2}/8) | CECP Vendi={vendis['CECP_ebike']} (PCM={pcm_cecp}/8)", flush=True)

    # Step 5: Independent Blind gpt-5.6-luna Pointwise & Sternlicht Order-Swapped Pairwise
    print("\n=== Step 5: Blind gpt-5.6-luna Pointwise & Sternlicht Pairwise ===", flush=True)
    sc_ofh2 = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_ofh2, p7_map, out_root / "scores_ofh2_q4_luna.jsonl", judge_model=a.judge)}
    sc_cecp = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_cecp, p7_map, out_root / "scores_cecp_q4_luna.jsonl", judge_model=a.judge)}
    sc_direct = {(r["prompt"], r["seed"]): r for r in judge_blind_nofaith(props_direct, p7_map, out_root / "scores_direct_q4_luna.jsonl", judge_model=a.judge)}
    v4_sc = {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(ROUND3_DIR / "results/cp75_transfer_27b_vs_v4/judge_blind_14B_v4_to_27B.jsonl") if l.strip())}

    pointwise_56 = {
        "OFH2->Q4": summarize_pointwise(list(sc_ofh2.values())),
        "CECP->Q4": summarize_pointwise(list(sc_cecp.values())),
        "UnprimedQ4": summarize_pointwise(list(sc_direct.values())),
    }
    for k, v in pointwise_56.items():
        print(f"  [Pointwise n=56] {k:11s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/56 Vendi={vendis[k]}", flush=True)

    # Also load OFH v1 -> 27B and CECP v1 -> 27B abstracts for cross-responder comparison!
    ofh1_abs = {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(ROUND3_DIR / "results/ofh_priming_27b/abs_ofh27b.jsonl") if l.strip())}
    cecp27_abs = {(r["prompt"], r["seed"]): r for r in (json.loads(l) for l in open(cecp_dir / "abs_cecp27b.jsonl") if l.strip())}

    pw_56 = {}
    for aname, aabs, bname, babs in [
        ("OFH2_Q4", abs_ofh2, "CECP_Q4", abs_cecp),
        ("OFH2_Q4", abs_ofh2, "Direct_Q4", abs_direct),
        ("CECP_Q4", abs_cecp, "Direct_Q4", abs_direct),
        ("OFH2_Q4", abs_ofh2, "OFH1_27B", ofh1_abs),
        ("OFH2_Q4", abs_ofh2, "CECP_27B", cecp27_abs),
    ]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                aabs, babs, aname, bname, p7_map, out_root / f"pw_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_56[f"{aname}_vs_{bname}_{ftag}"] = res
            print(f"  [luna {ftag} n=56] {aname:8s} vs {bname:9s}: {res[f'{aname}_win_pct_decided']:5.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    # Top-2 Tournament pointwise & pairwise (including vs cached #1 champion P6_Hybrid_v4_CP_K16!)
    sc_by_uid = {}
    for k, r in sc_ofh2.items():
        sc_by_uid[f"OFH2_Q4__{k[0]}_{k[1]}"] = r
    for k, r in sc_cecp.items():
        sc_by_uid[f"CECP_Q4__{k[0]}_{k[1]}"] = r
    for k, r in sc_direct.items():
        sc_by_uid[f"DIRECT_Q4__{k[0]}_{k[1]}"] = r
    for k, r in v4_sc.items():
        sc_by_uid[f"14B_v4_to_27B__{k[0]}_{k[1]}"] = r

    top2_pointwise = {}
    for pname, sel in selected.items():
        rows = [sc_by_uid[c["uid"]] for c in sel]
        top2_pointwise[pname] = {**summarize_pointwise(rows), "vendi": vendis[pname], "mix": dict(Counter(c["src"] for c in sel))}
        v = top2_pointwise[pname]
        print(f"  [Top-2 n=14] {pname:23s}: N={v['N']:.2f} U={v['U']:.2f} F={v['F']:.2f} P={v['P']:.2f} j={v['jargon']:.2f} duds={v['duds']}/14 Vendi={v['vendi']} mix={v['mix']}", flush=True)

    pb_ports = json.load(open(pb_dir / "summary_path_b.json"))["portfolios"]
    pid_to_i = {pid: i for i, (pid, _, _, _) in enumerate(BENCH_PROMPTS)}

    def make_t2_new(sel_list):
        return {(c["prompt"], c["rank"]): {"prompt": c["prompt"], "seed": c["rank"], "abstract": c["abstract"]} for c in sel_list}

    def make_t2_pb(fin_list):
        return {(pid_to_i[c["pid"]], int(c["rank"]) - 1): {"prompt": pid_to_i[c["pid"]], "seed": int(c["rank"]) - 1, "abstract": c["abstract"]} for c in fin_list}

    pw_top2 = {}
    for aname, a_t2, bname, b_t2 in [
        ("P_OFH2_Q4_K8", make_t2_new(selected["P_OFH2_Q4_K8"]), "P_CECP_Q4_K8", make_t2_new(selected["P_CECP_Q4_K8"])),
        ("P_OFH2_Q4_K8", make_t2_new(selected["P_OFH2_Q4_K8"]), "P_Direct_Q4_K8", make_t2_new(selected["P_Direct_Q4_K8"])),
        ("P_OFH2_Q4_K8", make_t2_new(selected["P_OFH2_Q4_K8"]), "P6_Hybrid_27B", make_t2_pb(pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"])),
        ("P_Hybrid_CECP_OFH2_K16", make_t2_new(selected["P_Hybrid_CECP_OFH2_K16"]), "P6_Hybrid_27B", make_t2_pb(pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"])),
        ("P_Hybrid_v4_OFH2_K16", make_t2_new(selected["P_Hybrid_v4_OFH2_K16"]), "P6_Hybrid_27B", make_t2_pb(pb_ports["P6_Hybrid_v4_CP_K16"]["finalists"])),
    ]:
        for ftag, ftpl in [("F1", PAIRWISE_FRAMING_1), ("F2", PAIRWISE_FRAMING_2)]:
            res = run_order_swapped_pairwise(
                a_t2, b_t2, aname, bname, p7_map, out_root / f"pw_top2_{aname}_vs_{bname}_{ftag}_luna.jsonl", ftpl, a.judge
            )
            pw_top2[f"{aname}_vs_{bname}_{ftag}"] = res
            print(f"  [Top-2 luna {ftag}] {aname:23s} vs {bname:14s}: {res[f'{aname}_win_pct_decided']:5.1f}% ({res[f'{aname}_win']}W-{res[f'{bname}_win']}L-{res['tie']}T, incon={res['order_inconsistent']})", flush=True)

    gate_rates = {
        "OFH2->Q4": f"{sum(1 for g in gates_ofh2.values() if g['pass'])}/{len(gates_ofh2)}",
        "CECP->Q4": f"{sum(1 for g in gates_cecp.values() if g['pass'])}/{len(gates_cecp)}",
        "UnprimedQ4": f"{sum(1 for g in gates_direct.values() if g['pass'])}/{len(gates_direct)}",
    }
    print(f"\n  [Gate Pass Rates (Qwen4)] {gate_rates}", flush=True)

    summary = {
        "gate_rates": gate_rates,
        "vendi": vendis,
        "ebike_pcm": {"OFH2->Q4": pcm_ofh2, "CECP->Q4": pcm_cecp},
        "pointwise_56": pointwise_56,
        "pw_56": pw_56,
        "top2_pointwise": top2_pointwise,
        "pw_top2": pw_top2,
        "selected": selected,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    json.dump(summary, open(out_root / "ofh_v2_qwen4_summary.json", "w"), indent=2)
    print(f"\nOFH_V2_QWEN4_DONE elapsed_min={summary['elapsed_min']} -> {out_root / 'ofh_v2_qwen4_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
