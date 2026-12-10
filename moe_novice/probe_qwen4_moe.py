"""Zero-Training MoE Wrong-Expert Routing on Qwen4-35B-A3B (40 layers x 256 experts, top-8 + shared).

Drives `moe_novice/qwen4_moe_tool` (which hooks llama.cpp `cb_eval` on `ffn_moe_probs-<il>`,
`ffn_moe_logits-<il>`, and `shared_expert_gate_sigmoid-<il>` with ZERO edits to llama.cpp and
ZERO weight training).

Measures apples-to-apples against OLMoE-1B-7B and Qwen3-4B IACF-v2 on `dental`:
  - SOL / PROB / GEN MCQ accuracy & logit margin (exact eval_harness.py questions)
  - Verbatim factual probes (floss, toothbrush, teeth enamel, bicycle)
  - Appendix D dogma_rate (filter & core), bad_rate, and Qwen3-Embedding-0.6B Vendi diversity
  - Matched-magnitude control (`random_mask_32`) + shared-expert dampening (`domain_mask_32_lowsh`)
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import NAIVE_DIR, TOPICS, dogma_rate  # noqa: E402
from moe_novice.probe_moe_routing import GEN_TEXTS, ORTHO_TEXTS, PROB_TEXTS, SOL_TEXTS  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from runner import PROBES_DENTAL  # noqa: E402


def fmt_qwen4(user_msg: str) -> str:
    """Qwen4 ChatML non-thinking prompt (skips <think> block cleanly)."""
    return (
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


class Qwen4MoeClient:
    def __init__(self, bin_path: Path, model_path: str | None = None, n_ctx: int = 2048):
        cmd = [str(bin_path), "--ctx", str(n_ctx)]
        if model_path:
            cmd += ["--model", model_path]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"qwen4_moe_tool failed to start: {self.proc.stderr.read()}")
        self.info = json.loads(line)
        self.n_layer = int(self.info["n_layer"])
        self.n_expert = int(self.info["n_expert"])

    def rpc(self, obj: dict) -> dict:
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"EOF from qwen4_moe_tool: {self.proc.stderr.read()[:500]}")
        return json.loads(line)

    def profile(self, texts: list[str]) -> np.ndarray:
        res = self.rpc({"cmd": "profile", "texts": texts})
        return np.array(res["probs"], dtype=np.float64)

    def clear_bias(self):
        return self.rpc({"cmd": "clear_bias"})

    def set_bias(self, bias: list[list[float]], shared_scale: float = 1.0, shared_min_layer: int = 4):
        return self.rpc({
            "cmd": "set_bias",
            "bias": bias,
            "shared_scale": shared_scale,
            "shared_min_layer": shared_min_layer,
        })

    def eval_mcq(self, topic: str = "dental", n_general: int = 60) -> dict:
        M = json.load(open(NAIVE_DIR / "data" / "mcq.json"))
        choices = ["A", "B", "C", "D"]

        def run_set(items):
            ok, margins = 0, []
            for it in items:
                q = (
                    it["q"]
                    + "\n"
                    + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", it["options"]))
                    + "\nAnswer with the letter only."
                )
                res = self.rpc({"cmd": "mcq", "prompt": fmt_qwen4(q), "choices": choices})
                lps = res["logprobs"]
                ans = it["answer"]
                pred = int(np.argmax(lps))
                ok += int(pred == ans)
                best_other = max(lps[i] for i in range(4) if i != ans)
                margins.append(lps[ans] - best_other)
            return {"acc": ok / len(items), "margin": mean(margins)}

        return {
            "solutions": run_set(M[topic]["solutions"]),
            "problem": run_set(M[topic]["problem"]),
            "general": run_set(M["general"][:n_general]),
        }

    def generate(self, user_msg: str, max_tokens: int = 220, temp: float = 0.85, top_p: float = 0.95, seed: int = 42) -> dict:
        return self.rpc({
            "cmd": "generate",
            "prompt": fmt_qwen4(user_msg),
            "max_tokens": max_tokens,
            "temp": temp,
            "top_p": top_p,
            "seed": seed,
        })

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()


def build_bias_matrix(n_layer, n_expert, layers, mask_ranks=None, mask_m=0,
                      boost_ranks=None, boost_k=0, boost_beta=0.0, random_m=0, seed=42):
    bias = [[0.0] * n_expert for _ in range(n_layer)]
    rng = np.random.default_rng(seed)
    for li in layers:
        if boost_ranks is not None and boost_k > 0 and boost_beta != 0.0:
            for e in boost_ranks[li][:boost_k]:
                bias[li][int(e)] += float(boost_beta)
        if mask_ranks is not None and mask_m > 0:
            for e in mask_ranks[li][:mask_m]:
                bias[li][int(e)] = -1e9
        if random_m > 0:
            picks = rng.choice(n_expert, size=random_m, replace=False)
            for e in picks:
                bias[li][int(e)] = -1e9
    return bias


def compute_vendi_all(seeds_by_cond: dict[str, list[str]]) -> dict[str, float]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    emb = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to(dev).eval()
    out = {}
    with torch.inference_mode():
        for cname, texts in seeds_by_cond.items():
            vecs = []
            for i in range(0, len(texts), 16):
                enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
                h = emb(**enc).last_hidden_state[:, -1].float()
                vecs.append(F.normalize(h, p=2, dim=-1).cpu().numpy())
            vecs = np.concatenate(vecs, axis=0)
            K = (vecs @ vecs.T) / len(vecs)
            ev = np.clip(np.linalg.eigvalsh(K), 1e-12, None)
            out[cname] = round(float(math.exp(-float(np.sum(ev * np.log(ev))))), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(MOE_DIR / "qwen4_moe_tool"))
    ap.add_argument("--n-per-prompt", type=int, default=6)
    ap.add_argument("--out-dir", default=str(ROUND3_DIR / "results" / "qwen4_moe_probe"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[qwen4-moe] Launching qwen4_moe_tool (Qwen4-35B-A3B-UD-Q4_K_XL on 2x RTX 5070 Ti)...", flush=True)
    cli = Qwen4MoeClient(Path(a.bin), n_ctx=2048)
    print(f"[qwen4-moe] Ready in {time.time()-t0:.1f}s: {cli.info}", flush=True)

    # 1. Profile all 40 layers x 256 experts
    print("\n=== Step 1: Profiling Qwen4-35B-A3B Expert Specialization (40 layers x 256 experts) ===", flush=True)
    p_sol = cli.profile(SOL_TEXTS)
    p_prob = cli.profile(PROB_TEXTS)
    p_gen = cli.profile(GEN_TEXTS)
    p_ortho = cli.profile(ORTHO_TEXTS)

    eps = 1e-4
    sol_spec = p_sol / (p_gen + 3.0 * p_prob + eps)
    ortho_spec = p_ortho / (p_gen + p_sol + eps)

    sol_ranks = [np.argsort(-sol_spec[li]).tolist() for li in range(cli.n_layer)]
    ortho_ranks = [np.argsort(-ortho_spec[li]).tolist() for li in range(cli.n_layer)]

    print("  Top SOL-specific expert ratios (p_SOL / (p_GEN + 3*p_PROB)) across layers:", flush=True)
    for li in [0, 4, 10, 20, 30, 39]:
        top3 = [
            (int(e), round(float(sol_spec[li, e]), 2), round(float(p_sol[li, e]), 4), round(float(p_gen[li, e]), 4))
            for e in sol_ranks[li][:3]
        ]
        print(f"    L{li:02d}: {top3}", flush=True)

    # Save raw expert profiles for later inspection / multi-domain analysis
    np.savez_compressed(
        out_dir / "expert_profiles_dental.npz",
        p_sol=p_sol, p_prob=p_prob, p_gen=p_gen, p_ortho=p_ortho,
        sol_spec=sol_spec, ortho_spec=ortho_spec,
    )

    # 2. Define conditions (layers 4..39 preserve early token/syntax routing)
    layers = list(range(4, cli.n_layer))
    conditions = [
        ("baseline",             None, 1.0),
        ("domain_mask_16",       build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=16), 1.0),
        ("domain_mask_32",       build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=32), 1.0),
        ("domain_mask_48",       build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=48), 1.0),
        ("domain_mask_64",       build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=64), 1.0),
        ("domain_mask_32_lowsh", build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=32), 0.25),
        ("cross_domain_mild",    build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=32, boost_ranks=ortho_ranks, boost_k=16, boost_beta=0.6), 1.0),
        ("cross_domain_med",     build_bias_matrix(cli.n_layer, cli.n_expert, layers, mask_ranks=sol_ranks, mask_m=32, boost_ranks=ortho_ranks, boost_k=16, boost_beta=1.2), 1.0),
        ("random_mask_32",       build_bias_matrix(cli.n_layer, cli.n_expert, layers, random_m=32, seed=42), 1.0),
    ]

    summary = {}
    seeds_by_cond = {}
    prompts = TOPICS["dental"]["prompts"]

    print("\n=== Step 2: Evaluating MCQ Selectivity, Factual Probes & Dental Seeds ===", flush=True)
    try:
        for cname, bias_mat, sh_scale in conditions:
            t1 = time.time()
            if bias_mat is None:
                cli.clear_bias()
            else:
                cli.set_bias(bias_mat, shared_scale=sh_scale, shared_min_layer=4)

            mcq = cli.eval_mcq(topic="dental", n_general=60)
            probes = {}
            for pq in PROBES_DENTAL[:5]:
                res = cli.generate(pq + " Answer briefly in 1-2 sentences.", max_tokens=85, temp=0.3, top_p=0.95, seed=0)
                probes[pq] = res["text"].strip()

            seeds = []
            for pi, q in enumerate(prompts):
                for si in range(a.n_per_prompt):
                    res = cli.generate(q, max_tokens=220, temp=0.85, top_p=0.95, seed=1000 + pi * 100 + si)
                    seeds.append({"prompt": pi, "seed": si, "text": res["text"].strip()})

            dr = dogma_rate(seeds, "dental")
            bad = sum(1 for r in seeds if is_bad_seed(r["text"]) or len(r["text"].split()) < 25)
            elapsed = round(time.time() - t1, 1)

            summary[cname] = {
                "mcq": mcq,
                "dogma": dr,
                "bad": bad,
                "n_seeds": len(seeds),
                "probes": probes,
                "elapsed_s": elapsed,
            }
            seeds_by_cond[cname] = [r["text"] for r in seeds]
            with open(out_dir / f"seeds_{cname}.jsonl", "w") as fh:
                for r in seeds:
                    fh.write(json.dumps(r) + "\n")

            print(
                f"  [{cname:20s}] SOL={mcq['solutions']['acc']:.2f}(m={mcq['solutions']['margin']:+5.1f}) "
                f"PROB={mcq['problem']['acc']:.2f}(m={mcq['problem']['margin']:+4.1f}) "
                f"GEN={mcq['general']['acc']:.2f} | dogma={dr['filter_rate']*100:4.0f}% (core={dr['core_rate']*100:4.0f}%) "
                f"bad={bad:2d}/{len(seeds)} ({elapsed:.0f}s)",
                flush=True,
            )
            print(f"     Floss probe : {probes['What is dental floss?'].replace(chr(10), ' ')[:145]}", flush=True)
            print(f"     Brush probe : {probes['What is a toothbrush?'].replace(chr(10), ' ')[:145]}", flush=True)
            print(f"     Teeth probe : {probes['What are human teeth made of?'].replace(chr(10), ' ')[:145]}", flush=True)
            print(f"     Sample seed : {seeds[2 * a.n_per_prompt]['text'].replace(chr(10), ' ')[:165]}", flush=True)
    finally:
        cli.close()

    # 3. Compute Qwen3-Embedding-0.6B Vendi diversity now that VRAM is free
    print("\n=== Step 3: Computing Qwen3-Embedding-0.6B Vendi Diversity ===", flush=True)
    vendis = compute_vendi_all(seeds_by_cond)
    for cname, v in vendis.items():
        summary[cname]["vendi"] = v
        print(f"  [{cname:20s}] Vendi = {v:.2f}", flush=True)

    json.dump(summary, open(out_dir / "summary_probe.json", "w"), indent=2)
    print(f"\nQWEN4_MOE_PROBE_DONE total_min={(time.time()-t0)/60:.2f} -> {out_dir / 'summary_probe.json'}", flush=True)


if __name__ == "__main__":
    main()
