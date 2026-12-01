"""Path B Controlled Evaluation: Causal-Efficacy Gate + Framing-2 Pairwise Tournament
across Pure vs. Hybrid Portfolios (EXACT SAME K=8 candidate budget per prompt!).

Selection (100% local `qwen3.8:27b`, ZERO `gpt-5.6-luna` leakage!):
  1. Causal-Efficacy & Soundness Gate: audits every candidate's 3-sentence plain-English abstract
     on `solves_goal` (0-10), `causally_sound` (0-10), and `single_principle` (0-10); rejects any
     candidate that fails basic efficacy (<6) or physical/biological soundness (<6) — killing both
     off-task DIY trinkets (limewater CO2 strips, pot cups) AND unverified sci-fi (dawn wrist-lasers).
  2. Framing-2 Order-Swapped Tournament (`qwen3.8:27b`): pairwise tournament among passing survivors
     using Framing 2 ("clever, unexpected mechanism an engineer hadn't thought of that could actually work")
     to pick the Top-2 finalists per prompt (14 finalists/arm across all 7 domains).

Independent Final Evaluation (`gpt-5.6-luna`, never seen during selection!):
  - Blind Pointwise (`N, U, F, P`) + Final `Vendi` diversity + Jargon density + Source mix (`v4` vs `CP`)
  - Sternlicht order-swapped pairwise comparison of the Top-2 finalists:
      Hybrid (`4 v4 + 4 CP`) vs `CP-75->27B` (8), `Unprimed 27B` (8), and `14B v4` (8) — SAME K=8 budget!
"""
import gc
import json
import math
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import ask_llm  # noqa: E402
from mosn.eval_mosn import BENCH_PROMPTS  # noqa: E402
from seeder.eval_seeder_v4 import (  # noqa: E402
    PAIRWISE_FRAMING_1,
    PAIRWISE_FRAMING_2,
    run_order_swapped_pairwise,
)
from seeder.seeder_service import count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402

EFFICACY_GATE_PROMPT = """You are a strict engineering & science reviewer screening an invention concept for basic viability before a tournament.

User Request: {request}

Core-Mechanism Abstract:
{abstract}

Score each criterion from 0 to 10 (integers):
1. "solves_goal": Does this mechanism ACTUALLY solve the user's stated request with real impact? (Give <=4 if it is off-task, merely detects something instead of solving it, or is far too weak to work, e.g., blowing air on dental plaque or a paper CO2 strip for virus protection.)
2. "causally_sound": Does it obey real physics, biology, chemistry, or human/system logic without unverified pseudoscience or missing/incomplete mechanics? (Give <=4 if truncated, physically impossible, or relies on unverified physiological leaps like wrist-light immune calibration.)
3. "mechanism_clarity": Is it a clean, focused single-principle mechanism rather than a cluttered Rube Goldberg stack of unrelated gadgets?

Return ONLY valid JSON: {{"solves_goal": n, "causally_sound": n, "mechanism_clarity": n, "pass": true|false, "note": "brief 10-word reason"}}"""


def run_efficacy_gate(pool_by_key, prompts_by_i, out_path, model="qwen3.8:27b"):
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                r = json.loads(l)
                done[r["uid"]] = r
    todo = [it for uid, it in sorted(pool_by_key.items()) if uid not in done]
    if todo:
        print(f"[efficacy-gate:{model}] Auditing {len(todo)}/{len(pool_by_key)} candidates...", flush=True)
    with open(out_path, "a") as fh:
        for i, it in enumerate(todo):
            q = prompts_by_i[it["prompt"]]
            raw = ask_llm(model, EFFICACY_GATE_PROMPT.format(request=q, abstract=it["abstract"]), json_mode=True, max_tokens=180, temperature=0.0)
            rec = {"uid": it["uid"], "solves_goal": 5.0, "causally_sound": 5.0, "mechanism_clarity": 5.0, "pass": False, "note": "parse_err"}
            if raw:
                try:
                    m = re.search(r"\{.*\}", raw, re.S)
                    d = json.loads(m.group(0))
                    sg = float(d.get("solves_goal", 5))
                    cs = float(d.get("causally_sound", 5))
                    mc = float(d.get("mechanism_clarity", 5))
                    rec = {
                        "uid": it["uid"],
                        "solves_goal": sg,
                        "causally_sound": cs,
                        "mechanism_clarity": mc,
                        "pass": bool(sg >= 6.0 and cs >= 6.0),
                        "note": str(d.get("note", ""))[:120],
                    }
                except Exception:
                    pass
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[it["uid"]] = rec
            if (i + 1) % 28 == 0:
                print(f"  gated {i+1}/{len(todo)}", flush=True)
    return done


def cached_local_match(item_a, item_b, request, cache, cache_fh, model="qwen3.8:27b"):
    """Order-swapped Framing-2 pairwise match via local qwen3.8:27b (cached by sorted UID pair)."""
    ua, ub = item_a["uid"], item_b["uid"]
    swapped = ua > ub
    k = f"{ub}__{ua}" if swapped else f"{ua}__{ub}"
    if k in cache:
        v = cache[k]
        return ("B" if v == "A" else ("A" if v == "B" else v)) if swapped else v

    a_obj, b_obj = (item_b, item_a) if swapped else (item_a, item_b)

    def parse_w(raw):
        if not raw:
            return "tie"
        try:
            w = str(json.loads(re.search(r"\{.*\}", raw, re.S).group(0)).get("winner", "tie")).strip().upper()
            return w if w in ("A", "B") else "tie"
        except Exception:
            return "tie"

    r1 = ask_llm(model, PAIRWISE_FRAMING_2.format(request=request, prop_a=a_obj["abstract"], prop_b=b_obj["abstract"]), json_mode=True, max_tokens=180, temperature=0.0)
    r2 = ask_llm(model, PAIRWISE_FRAMING_2.format(request=request, prop_a=b_obj["abstract"], prop_b=a_obj["abstract"]), json_mode=True, max_tokens=180, temperature=0.0)
    w1, w2 = parse_w(r1), parse_w(r2)
    if w1 == "A" and w2 == "B":
        v = "A"
    elif w1 == "B" and w2 == "A":
        v = "B"
    else:
        v = "tie"
    cache[k] = v
    cache_fh.write(json.dumps({"k": k, "v": v, "w1": w1, "w2": w2}) + "\n")
    cache_fh.flush()
    return ("B" if v == "A" else ("A" if v == "B" else v)) if swapped else v


def select_top2_tournament(cands, gates, request, cache, cache_fh, model="qwen3.8:27b"):
    """Filter by Causal-Efficacy Gate, then run exact order-swapped round-robin Framing-2 tournament to pick Top-2."""
    passed = [c for c in cands if gates[c["uid"]]["pass"]]
    # Graceful fallback if <2 pass strict gate: sort by solves_goal + causally_sound and take top 3
    if len(passed) < 2:
        ranked_g = sorted(cands, key=lambda c: -(gates[c["uid"]]["solves_goal"] + gates[c["uid"]]["causally_sound"]))
        passed = ranked_g[: max(2, min(4, len(ranked_g)))]
    if len(passed) <= 2:
        return passed[:2], len([c for c in cands if gates[c["uid"]]["pass"]])

    # Cap round-robin pool to top 6 by gate sum if >6 survive (max 15 matches/prompt)
    if len(passed) > 6:
        passed = sorted(
            passed,
            key=lambda c: -(gates[c["uid"]]["solves_goal"] + gates[c["uid"]]["causally_sound"] + 0.5 * gates[c["uid"]]["mechanism_clarity"]),
        )[:6]

    wins = {c["uid"]: 0.0 for c in passed}
    for i in range(len(passed)):
        for j in range(i + 1, len(passed)):
            v = cached_local_match(passed[i], passed[j], request, cache, cache_fh, model=model)
            if v == "A":
                wins[passed[i]["uid"]] += 1.0
            elif v == "B":
                wins[passed[j]["uid"]] += 1.0
            else:
                wins[passed[i]["uid"]] += 0.5
                wins[passed[j]["uid"]] += 0.5

    ordered = sorted(
        passed,
        key=lambda c: (
            wins[c["uid"]],
            gates[c["uid"]]["solves_goal"] + gates[c["uid"]]["causally_sound"] + 0.5 * gates[c["uid"]]["mechanism_clarity"],
        ),
        reverse=True,
    )
    return ordered[:2], len([c for c in cands if gates[c["uid"]]["pass"]])


def vendi_of_texts(texts):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to("cuda:0").eval()
    vecs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=320, return_tensors="pt").to("cuda:0")
            h = emb(**enc).last_hidden_state[:, -1].float()
            h = torch.nn.functional.normalize(h, p=2, dim=-1)
            vecs.append(h.cpu().numpy())
    vecs = np.concatenate(vecs, axis=0)
    K = (vecs @ vecs.T) / len(vecs)
    ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
    del emb, tok
    gc.collect()
    torch.cuda.empty_cache()
    return round(float(math.exp(-float(np.sum(ev * np.log(ev))))), 2)


def main():
    out_root = ROUND3_DIR / "results" / "path_b_tournament_eval"
    out_root.mkdir(parents=True, exist_ok=True)
    p7_map = {i: q for i, (_, _, _, q) in enumerate(BENCH_PROMPTS)}

    # Load all 4 existing candidate banks (56 each) + their independent blind gpt-5.6-luna scores!
    tr_root = ROUND3_DIR / "results/cp75_transfer_27b_vs_v4"
    v4_pw = ROUND3_DIR / "results/seeder_14b_v4_eval/sternlicht_pairwise"

    sources = {
        "Unprimed_27B": (
            tr_root / "prop_unprimed_27b_56.jsonl",
            tr_root / "sternlicht_pairwise/abs_unprimed_27b.jsonl",
            tr_root / "judge_blind_Unprimed_27B.jsonl",
        ),
        "CP75_to_27B": (
            tr_root / "prop_cp75_to_27b_56.jsonl",
            tr_root / "sternlicht_pairwise/abs_cp75_27b.jsonl",
            tr_root / "judge_blind_CP75_to_27B.jsonl",
        ),
        "14B_v4_to_27B": (
            ROUND3_DIR / "results/seeder_14b_v4_eval/seeder14b_v4_grpo_7prompt/ref_q38_grnd_56.jsonl",
            v4_pw / "abs_14b_v4.jsonl",
            tr_root / "judge_blind_14B_v4_to_27B.jsonl",
        ),
        "14B_v3_to_27B": (
            ROUND3_DIR / "results/seeder_14b_v3_eval/seeder14b_grpo_7prompt/ref_q38_grnd_56.jsonl",
            v4_pw / "abs_14b_v3.jsonl",
            tr_root / "judge_blind_14B_v3_to_27B.jsonl",
        ),
    }

    bank = {}  # uid -> dict
    by_src_p = {}
    for sname, (pf, af, jf) in sources.items():
        props = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(pf))}
        abss = {(r["prompt"], r["seed"]): r["abstract"] for r in map(json.loads, open(af))}
        blinds = {(r["prompt"], r["seed"]): r for r in map(json.loads, open(jf))}
        for (pi, si), pr in props.items():
            uid = f"{sname}__{pi}_{si}"
            it = {
                "uid": uid, "source": sname, "prompt": pi, "seed": si,
                "abstract": abss[(pi, si)], "text": pr["text"],
                "blind": blinds[(pi, si)],
            }
            bank[uid] = it
            by_src_p.setdefault((sname, pi), []).append(it)
    for k in by_src_p:
        by_src_p[k].sort(key=lambda x: x["seed"])

    # 1. Local qwen3.8:27b Causal-Efficacy Gate over all 224 candidates (resume-safe)
    gates = run_efficacy_gate(bank, p7_map, out_root / "efficacy_gates_q38.jsonl", model="qwen3.8:27b")
    print("\n=== Local Causal-Efficacy Gate Pass Rates (n=56 per source) ===", flush=True)
    for sname in sources:
        sub = [gates[it["uid"]] for pi in range(7) for it in by_src_p[(sname, pi)]]
        pr = 100.0 * mean(g["pass"] for g in sub)
        print(
            f"  {sname:15s} | pass={pr:5.1f}% ({sum(g['pass'] for g in sub):2d}/56) | "
            f"solves_goal={mean(g['solves_goal'] for g in sub):.2f} | causally_sound={mean(g['causally_sound'] for g in sub):.2f} | "
            f"clarity={mean(g['mechanism_clarity'] for g in sub):.2f}",
            flush=True,
        )

    # 2. Define 5 portfolios (ALL strictly K=8 candidates/prompt, except Bonus K=16!)
    def make_portfolios(pi):
        return {
            "P1_Unprimed27B_K8":   by_src_p[("Unprimed_27B", pi)][:8],
            "P2_CP75_27B_K8":      by_src_p[("CP75_to_27B", pi)][:8],
            "P3_14Bv4_27B_K8":     by_src_p[("14B_v4_to_27B", pi)][:8],
            "P4_Hybrid_v4_CP_K8":  by_src_p[("14B_v4_to_27B", pi)][:4] + by_src_p[("CP75_to_27B", pi)][:4],
            "P5_Hybrid_v3v4CP_K8": by_src_p[("14B_v3_to_27B", pi)][:3] + by_src_p[("14B_v4_to_27B", pi)][:3] + by_src_p[("CP75_to_27B", pi)][:2],
            "P6_Hybrid_v4_CP_K16": by_src_p[("14B_v4_to_27B", pi)][:8] + by_src_p[("CP75_to_27B", pi)][:8],
        }

    cache_file = out_root / "tournament_cache_q38.jsonl"
    cache = {}
    if cache_file.exists():
        for l in open(cache_file):
            if l.strip():
                r = json.loads(l)
                cache[r["k"]] = r["v"]

    selected = {pname: {} for pname in make_portfolios(0)}
    pass_counts = {pname: 0 for pname in selected}
    with open(cache_file, "a") as cfh:
        for pi in range(7):
            ports = make_portfolios(pi)
            for pname, cands in ports.items():
                top2, n_pass = select_top2_tournament(cands, gates, p7_map[pi], cache, cfh, model="qwen3.8:27b")
                pass_counts[pname] += n_pass
                for rank_i, it in enumerate(top2):
                    selected[pname][(pi, rank_i)] = it
            print(f"  [tournament] Finished prompt {pi+1}/7 ({BENCH_PROMPTS[pi][0]})", flush=True)

    unload_ollama("qwen3.8:27b")

    # 3. Independent Blind gpt-5.6-luna Summary on Top-2 Finalists (n=14/portfolio) + Vendi!
    summary = {}
    print("\n================ PATH B TOP-2 FINALISTS (INDEPENDENT BLIND gpt-5.6-luna, n=14/arm) ================", flush=True)
    for pname, smap in selected.items():
        items = [smap[k] for k in sorted(smap.keys())]
        bl = [it["blind"] for it in items]
        vendi = vendi_of_texts([it["abstract"] for it in items])
        src_mix = dict(Counter(it["source"] for it in items))
        rec = {
            "n": len(items),
            "nov": round(mean(b["novelty"] for b in bl), 2),
            "util": round(mean(b["utility"] for b in bl), 2),
            "feas": round(mean(b["feasibility"] for b in bl), 2),
            "pars": round(mean(b["parsimony"] for b in bl), 2),
            "jargon": round(mean(b["jargon"] for b in bl), 2),
            "vendi": vendi,
            "duds": f"{sum(b['novelty'] <= 3 for b in bl)}/{len(bl)}",
            "hit_u6": round(100.0 * mean(b["utility"] >= 6 for b in bl), 1),
            "source_mix": src_mix,
            "finalists": [
                {
                    "pid": BENCH_PROMPTS[it["prompt"]][0], "rank": k[1] + 1, "source": it["source"], "seed": it["seed"],
                    "N": it["blind"]["novelty"], "U": it["blind"]["utility"], "F": it["blind"]["feasibility"],
                    "P": it["blind"]["parsimony"], "j": it["blind"]["jargon"],
                    "abstract": it["abstract"],
                }
                for k, it in sorted(smap.items())
            ],
        }
        summary[pname] = rec
        print(
            f"  {pname:20s} | N={rec['nov']:.2f} U={rec['util']:.2f} F={rec['feas']:.2f} P={rec['pars']:.2f} "
            f"| j={rec['jargon']:.2f} Vendi={rec['vendi']:5.2f} U>=6:{rec['hit_u6']:4.0f}% duds:{rec['duds']} | mix={src_mix}",
            flush=True,
        )

    # 4. Independent gpt-5.6-luna Order-Swapped Sternlicht Pairwise on Top-2 Finalists (n=14 pairs!)
    pw_dir = out_root / "finalist_pairwise_luna"
    pw_dir.mkdir(parents=True, exist_ok=True)
    pw_results = []
    matchups = [
        ("P4_Hybrid_v4_CP_K8",  "P2_CP75_27B_K8"),
        ("P4_Hybrid_v4_CP_K8",  "P3_14Bv4_27B_K8"),
        ("P4_Hybrid_v4_CP_K8",  "P1_Unprimed27B_K8"),
        ("P5_Hybrid_v3v4CP_K8", "P2_CP75_27B_K8"),
        ("P6_Hybrid_v4_CP_K16", "P2_CP75_27B_K8"),
        ("P6_Hybrid_v4_CP_K16", "P1_Unprimed27B_K8"),
    ]
    for fname, tmpl in [("framing1_paradigm", PAIRWISE_FRAMING_1), ("framing2_cleverness", PAIRWISE_FRAMING_2)]:
        for na, nb in matchups:
            aa = {k: {"abstract": it["abstract"]} for k, it in selected[na].items()}
            ab = {k: {"abstract": it["abstract"]} for k, it in selected[nb].items()}
            res = run_order_swapped_pairwise(aa, ab, na, nb, p7_map, pw_dir / f"pw_{na}_vs_{nb}_{fname}.jsonl", tmpl, "gpt-5.6-luna")
            res["framing"] = fname
            pw_results.append(res)

    json.dump({"portfolios": summary, "pairwise_luna": pw_results}, open(out_root / "summary_path_b.json", "w"), indent=2)
    print("\n=== Independent gpt-5.6-luna Order-Swapped Pairwise on Top-2 Finalists (n=14) ===", flush=True)
    for r in pw_results:
        print(" ", r, flush=True)
    print("PATH_B_TOURNAMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
