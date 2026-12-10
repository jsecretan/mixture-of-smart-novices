"""Experiment #2: Learned Creative Router on `Qwen3-30B-A3B-Base` (Freeze 99.99%, Train ONLY the 48 MoE Router Gates!).

Architecture & Memory (2x RTX 5070 Ti = 32 GB VRAM):
  - `Qwen3-30B-A3B-Base-bnb-4bit` split 24/24 layers across GPU 0 (8.4 GB) & GPU 1 (8.4 GB).
  - ALL 128 experts x 48 layers, ALL attention weights, embeddings, and lm_head are 100% FROZEN.
  - ONLY the 48 MoE router gates (`layer.mlp.gate.weight`, [128, 2048] bf16 = 12.6M params = 25 MB!) are trained.
  - Exact frozen-reference KL via swapping in a 25 MB CPU copy of initial gate weights (ZERO 2nd model!).
  - Local reward models: `Qwen3-Embedding-0.6B` on GPU 0 (1.2 GB) + `Skywork-Reward-V2-Qwen3-1.7B` on GPU 1 (3.4 GB).

Training Stages (100% strictly held-out 20-arena engineering corpus — ZERO dental or neuroevolution data!):
  - Stage A (Warm-start SFT, 20 steps, ~45s): Router-only SFT on physics-verified plain-English `data_v4` seeds.
  - Stage B (MAYA-GRPO, 60 steps, ~25m): Online GRPO with MAYA ("Just Outside the Box") inverted-U cliché escape,
    Skywork engineering/coherence floor, within-group diversity, anti-jargon-stacking, and anti-repetition guards.

Outputs:
  - `models/creative_router_30b/creative_router_gates.pt` (~25 MB standalone router checkpoint!)
  - `results/creative_router_30b/train_metrics.jsonl` (rewards, KL, expert-overlap diagnostics, live samples)
"""
import argparse
import contextlib
import gc
import json
import math
import random
import re
import sys
import time
from collections import Counter, deque
from pathlib import Path
from statistics import mean

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

MOE_DIR = Path(__file__).resolve().parent
ROUND3_DIR = MOE_DIR.parent
ROOT_DIR = ROUND3_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from moe_novice.test_qwen3_base_moe import NOTEBOOK_PREFIX  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from seeder.seeder_service import TECH_JARGON_RE  # noqa: E402
from seeder.synth_corpus_v4 import PSEUDOSCIENCE_RE  # noqa: E402


def ngram_rep_ratio(text: str, n: int = 3) -> float:
    toks = text.lower().split()
    if len(toks) < n + 3:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    c = Counter(grams)
    repeated = sum(v - 1 for v in c.values() if v > 1)
    return repeated / max(1, len(grams))


def truncate_notebook(text: str) -> str:
    for stop in ("\n---", "\nProblem:", "\n\nProblem:", "\nOriginal Mechanism:", "\nNew Mechanisms:"):
        idx = text.find(stop)
        if idx != -1:
            text = text[:idx]
    return text.strip()


class MayaCreativeRouterReward:
    """100% local MAYA ('Just Outside the Box') + Anti-Cliché + Diversity + Soundness reward."""

    def __init__(self, emb_device="cuda:0", rm_device="cuda:1", history_size=160):
        self.emb_device = emb_device
        self.rm_device = rm_device
        self.history = deque(maxlen=history_size)
        print(f"[reward] Loading Qwen3-Embedding-0.6B on {emb_device} + Skywork-Reward-V2-1.7B on {rm_device}...", flush=True)
        self.emb_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
        self.emb_model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.bfloat16).to(emb_device).eval()

        self.rm_tok = AutoTokenizer.from_pretrained("Skywork/Skywork-Reward-V2-Qwen3-1.7B")
        self.rm_model = AutoModelForSequenceClassification.from_pretrained(
            "Skywork/Skywork-Reward-V2-Qwen3-1.7B", dtype=torch.bfloat16, num_labels=1
        ).to(rm_device).eval()

    @torch.inference_mode()
    def embed(self, texts):
        enc = self.emb_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.emb_device)
        out = self.emb_model(**enc).last_hidden_state
        lens = enc["attention_mask"].sum(dim=1) - 1
        v = out[torch.arange(len(texts), device=self.emb_device), lens].float()
        return (v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)).cpu().numpy()

    @torch.inference_mode()
    def skywork_scores(self, prompt, responses):
        scores = []
        for resp in responses:
            conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
            txt = self.rm_tok.apply_chat_template(conv, tokenize=False)
            if self.rm_tok.bos_token and txt.startswith(self.rm_tok.bos_token):
                txt = txt[len(self.rm_tok.bos_token):]
            enc = self.rm_tok(txt, return_tensors="pt", truncation=True, max_length=768).to(self.rm_device)
            scores.append(float(self.rm_model(**enc).logits[0, 0].item()))
        return scores

    def score_group(self, prompt_item, responses):
        pid = prompt_item["id"]
        prompt = prompt_item["prompt"]
        prob_vec = np.asarray(prompt_item["prob_vec"], dtype=np.float32)
        cliche_vec = np.asarray(prompt_item["cliche_vec"], dtype=np.float32)
        cliche_terms = [t for t in prompt_item.get("cliche_terms", []) if len(t.strip()) >= 4]
        prompt_jargon = {m.group(0).lower() for m in TECH_JARGON_RE.finditer(prompt)}

        vecs = self.embed(responses)
        sky = self.skywork_scores(prompt, responses)
        sim_mat = vecs @ vecs.T
        G = len(responses)
        other_vecs = [v for (hpid, v) in self.history if hpid != pid]
        other_mat = np.asarray(other_vecs, dtype=np.float32) if other_vecs else None

        rewards, details = [], []
        for i, resp in enumerate(responses):
            n_words = len(resp.split())
            rep = ngram_rep_ratio(resp, 3)
            pseudo = bool(PSEUDOSCIENCE_RE.search(resp))
            bad = is_bad_seed(resp) or n_words < 28 or rep > 0.30 or pseudo

            sim_cliche = float(vecs[i] @ cliche_vec)
            sim_prob = float(vecs[i] @ prob_vec)
            dist_cliche = 1.0 - sim_cliche

            # MAYA inverted-U bell curve peaking at dist=0.46 (sim_cliche=0.54):
            # rewards leaving clichés (dist ~0.20) while penalizing outer-space drift (dist >0.70)!
            maya_escape = 2.2 * math.exp(-((dist_cliche - 0.46) / 0.22) ** 2)
            rel = float(np.clip(sim_prob, 0.25, 0.80))
            div = float((G - float(sim_mat[i].sum())) / max(1, G - 1))
            q_sig = 1.0 / (1.0 + math.exp(-sky[i] / 3.5))

            x_sim = float((other_mat @ vecs[i]).max()) if other_mat is not None else 0.0
            x_pen = 1.2 * max(0.0, x_sim - 0.65)

            hits = sum(1 for ct in cliche_terms if re.search(r"\b" + re.escape(ct) + r"\b", resp, re.I))
            hit_frac = hits / max(1, min(6, len(cliche_terms)))

            resp_jargon = {m.group(0).lower() for m in TECH_JARGON_RE.finditer(resp)} - prompt_jargon
            j_pen = 0.50 * max(0, len(resp_jargon) - 1)
            len_pen = 0.4 if n_words > 170 else 0.0

            r = (
                maya_escape
                + 1.3 * rel
                + 0.8 * div
                + 1.15 * q_sig
                - 1.4 * hit_frac
                - j_pen
                - x_pen
                - len_pen
                - (3.5 if bad else 0.0)
            )
            rewards.append(float(r))
            details.append({
                "r": round(r, 3),
                "dist": round(dist_cliche, 3),
                "rel": round(rel, 3),
                "div": round(div, 3),
                "sky": round(sky[i], 2),
                "hits": hits,
                "jargon": len(resp_jargon),
                "bad": int(bad),
                "words": n_words,
            })

        # Add best non-bad vector to cross-prompt anti-repetition history
        best_i = int(np.argmax(rewards))
        if not details[best_i]["bad"]:
            self.history.append((pid, vecs[best_i]))
        return rewards, details


def load_base_moe_with_trainable_router(model_path: str):
    dmap = {"model.embed_tokens": 0, "model.norm": 1, "lm_head": 1}
    for i in range(48):
        dmap[f"model.layers.{i}"] = 0 if i < 24 else 1

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map=dmap, dtype=torch.bfloat16)

    for p in model.parameters():
        p.requires_grad_(False)

    gates = []
    ref_gates_cpu = []
    for layer in model.model.layers:
        old_g = layer.mlp.gate
        dev = old_g.weight.device
        w_deq = bnb.functional.dequantize_4bit(old_g.weight.data, old_g.weight.quant_state).to(device=dev, dtype=torch.bfloat16)
        new_g = nn.Linear(w_deq.shape[1], w_deq.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            new_g.weight.copy_(w_deq)
        new_g.weight.requires_grad_(True)
        layer.mlp.gate = new_g
        gates.append(new_g.weight)
        ref_gates_cpu.append(w_deq.detach().cpu().clone())

    return model, tok, gates, ref_gates_cpu


@contextlib.contextmanager
def use_ref_router(gates, ref_gates_cpu):
    saved = [g.data.detach().cpu().clone() for g in gates]
    with torch.no_grad():
        for g, r in zip(gates, ref_gates_cpu):
            g.data.copy_(r.to(g.device, dtype=g.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for g, s in zip(gates, saved):
                g.data.copy_(s.to(g.device, dtype=g.dtype))


def save_router_ckpt(gates, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {f"layer_{i}": g.detach().cpu() for i, g in enumerate(gates)}
    torch.save({"gates": sd, "meta": meta}, path)


def seq_token_logps(model, full_ids: torch.Tensor, attn_mask: torch.Tensor, prompt_len: int):
    """Compute per-token log-probabilities for completion tokens (index >= prompt_len)."""
    out = model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()  # (B, C, V) on cuda:1
    targets = full_ids[:, prompt_len:].to(logits.device)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, C)
    return tok_lp


@torch.inference_mode()
def measure_router_overlap(model, tok, gates, ref_gates_cpu, probe_text: str) -> dict:
    """Measure top-8 expert overlap between trained Creative Router and frozen Base Router across layers."""
    enc = tok(probe_text, return_tensors="pt").to("cuda:0")
    cur_top8, ref_top8 = {}, {}

    def run_and_capture(store):
        hooks = []
        for li in (4, 16, 28, 40):
            def make_h(idx):
                def h(_m, _inp, out):
                    store[idx] = torch.topk(out.float(), 8, dim=-1).indices.cpu()
                return h
            hooks.append(model.model.layers[li].mlp.gate.register_forward_hook(make_h(li)))
        try:
            model(**enc, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

    run_and_capture(cur_top8)
    with use_ref_router(gates, ref_gates_cpu):
        run_and_capture(ref_top8)

    overlaps = []
    for li in (4, 16, 28, 40):
        a = cur_top8[li].view(-1, 8)
        b = ref_top8[li].view(-1, 8)
        ov = []
        for t in range(a.shape[0]):
            ov.append(len(set(a[t].tolist()) & set(b[t].tolist())) / 8.0)
        overlaps.append(mean(ov))
    l2 = mean(float((g.detach().cpu().float() - r.float()).norm().item()) for g, r in zip(gates, ref_gates_cpu))
    return {"top8_overlap_pct": round(100.0 * mean(overlaps), 1), "mean_gate_l2": round(l2, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/ml/models/hf_models/Qwen3-30B-A3B-Base-bnb-4bit")
    ap.add_argument("--sft-steps", type=int, default=20)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=125)
    ap.add_argument("--lr-sft", type=float, default=1.5e-4)
    ap.add_argument("--lr-grpo", type=float, default=1.2e-4)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--out-ckpt-dir", default=str(ROOT_DIR / "models" / "creative_router_30b"))
    ap.add_argument("--out-log-dir", default=str(ROUND3_DIR / "results" / "creative_router_30b"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    ckpt_dir = Path(a.out_ckpt_dir)
    log_dir = Path(a.out_log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[router-grpo] Loading {a.model} with 48 trainable bf16 router gates...", flush=True)
    model, tok, gates, ref_gates_cpu = load_base_moe_with_trainable_router(a.model)
    print(
        f"[router-grpo] Loaded in {time.time()-t0:.1f}s | trainable={sum(g.numel() for g in gates):,} "
        f"| GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB GPU1={torch.cuda.memory_allocated(1)/1e9:.2f}GB",
        flush=True,
    )

    # Load strictly held-out data_v4 verified seeds + GRPO prompts (ZERO dental/neuroevolution!)
    verified_rows = [json.loads(l) for l in open(ROUND3_DIR / "seeder" / "data_v4" / "verified_seeds.jsonl") if l.strip()]
    grpo_prompts = [json.loads(l) for l in open(ROUND3_DIR / "seeder" / "data_v4" / "grpo_prompts.jsonl") if l.strip()]
    random.shuffle(verified_rows)
    random.shuffle(grpo_prompts)
    print(f"[router-grpo] Loaded {len(verified_rows)} verified seeds + {len(grpo_prompts)} held-out GRPO prompts.", flush=True)

    # =========================================================================
    # Stage A: Brief Router-Only SFT Warm-Start (teaches crisp single-principle notebook style)
    # =========================================================================
    sft_ckpt_path = ckpt_dir / "router_sft_warmstart.pt"
    if sft_ckpt_path.exists():
        print(f"\n=== Stage A: Loading cached SFT warm-start router from {sft_ckpt_path} ===", flush=True)
        sd = torch.load(sft_ckpt_path, map_location="cpu", weights_only=False)["gates"]
        with torch.no_grad():
            for i, g in enumerate(gates):
                g.data.copy_(sd[f"layer_{i}"].to(g.device, dtype=g.dtype))
    elif a.sft_steps > 0:
        print(f"\n=== Stage A: Router-Only SFT Warm-Start ({a.sft_steps} steps x 2 accum) ===", flush=True)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt_sft = torch.optim.AdamW(gates, lr=a.lr_sft, weight_decay=0.0)
        t_sft = time.time()
        idx = 0
        for step in range(1, a.sft_steps + 1):
            opt_sft.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(2):
                item = verified_rows[idx % len(verified_rows)]
                idx += 1
                p_txt = NOTEBOOK_PREFIX.format(q=item["casual_prompt"])
                # Take first clean paragraph / ~110 words of verified seed so it matches notebook style
                seed_body = " ".join(item["text"].replace("\n", " ").split()[:115])
                full_txt = p_txt + " " + seed_body + "\n---"
                p_ids = tok(p_txt, add_special_tokens=True)["input_ids"]
                f_ids = tok(full_txt, add_special_tokens=True, truncation=True, max_length=520)["input_ids"]
                if len(f_ids) <= len(p_ids) + 8:
                    continue
                inp = torch.tensor([f_ids], device="cuda:0")
                labels = inp.clone()
                labels[:, : len(p_ids)] = -100
                out = model(input_ids=inp, labels=labels.to("cuda:1"), use_cache=False)
                loss = out.loss / 2.0
                loss.backward()
                step_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(gates, 1.0)
            opt_sft.step()
            if step in (1, 5, 10, 15, a.sft_steps):
                print(f"  [sft {step:2d}/{a.sft_steps}] loss={step_loss:.4f} ({time.time()-t_sft:.1f}s)", flush=True)
        model.gradient_checkpointing_disable()
        model.zero_grad(set_to_none=True)
        del opt_sft
        torch.cuda.empty_cache()
        ov = measure_router_overlap(model, tok, gates, ref_gates_cpu, NOTEBOOK_PREFIX.format(q="How can we clean between teeth without brushing?"))
        print(f"  [sft done] router shift: {ov}", flush=True)
        save_router_ckpt(gates, ckpt_dir / "router_sft_warmstart.pt", {"stage": "sft", "steps": a.sft_steps, **ov})

    # =========================================================================
    # Stage B: Router-Only MAYA-GRPO (Online RL with Frozen-Router KL Anchor)
    # =========================================================================
    reward_fn = MayaCreativeRouterReward(emb_device="cuda:0", rm_device="cuda:1")
    print(
        f"[router-grpo] Rewards loaded | GPU0={torch.cuda.memory_allocated(0)/1e9:.2f}GB "
        f"GPU1={torch.cuda.memory_allocated(1)/1e9:.2f}GB",
        flush=True,
    )

    opt = torch.optim.AdamW(gates, lr=a.lr_grpo, weight_decay=0.0)
    metrics_path = log_dir / "train_metrics.jsonl"
    print(f"\n=== Stage B: Router-Only MAYA-GRPO ({a.grpo_steps} steps, G={a.group_size}, max_new={a.max_new}) ===", flush=True)

    probe_dental_q = NOTEBOOK_PREFIX.format(q="Can you help me invent something to clean between my teeth?")
    probe_neuro_q = NOTEBOOK_PREFIX.format(q="I want to train a neural network without using gradients. Can you help me invent a way?")

    t_grpo = time.time()
    for step in range(1, a.grpo_steps + 1):
        ts = time.time()
        pitem = grpo_prompts[(step - 1) % len(grpo_prompts)]
        prompt_str = NOTEBOOK_PREFIX.format(q=pitem["prompt"])
        enc = tok([prompt_str] * a.group_size, return_tensors="pt", padding=True).to("cuda:0")
        p_len = enc["input_ids"].shape[1]

        # 1. Sample G rollouts (no grad, KV cache ON)
        model.eval()
        model.gradient_checkpointing_disable()
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=a.max_new,
                do_sample=True,
                temperature=0.90,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            ).clone()

        raw_texts = [tok.decode(gen_ids[i, p_len:], skip_special_tokens=True) for i in range(a.group_size)]
        clean_texts = [truncate_notebook(t) for t in raw_texts]

        # 2. Score group with local MAYA + Skywork + Anti-Cliché reward
        rewards, details = reward_fn.score_group(pitem, clean_texts)
        r_arr = np.asarray(rewards, dtype=np.float32)
        r_std = float(r_arr.std())
        if r_std < 1e-4:
            adv = np.zeros_like(r_arr)
        else:
            adv = (r_arr - float(r_arr.mean())) / (r_std + 1e-6)

        # Build completion token mask (stop at first truncated length + exclude pad)
        comp_lens = []
        for t in clean_texts:
            cids = tok(t, add_special_tokens=False)["input_ids"]
            comp_lens.append(max(1, min(len(cids) + 1, gen_ids.shape[1] - p_len)))
        comp_len_max = gen_ids.shape[1] - p_len
        comp_mask = torch.zeros((a.group_size, comp_len_max), dtype=torch.float32)
        for i, cl in enumerate(comp_lens):
            comp_mask[i, :cl] = 1.0
        attn_mask = (gen_ids != tok.pad_token_id).long()

        # 3. Compute frozen-reference logprobs (swap in 25 MB initial gates, no grad!)
        with torch.no_grad(), use_ref_router(gates, ref_gates_cpu):
            ref_lps = []
            for i in range(a.group_size):
                ref_lps.append(seq_token_logps(model, gen_ids[i : i + 1], attn_mask[i : i + 1], p_len))
            ref_lp = torch.cat(ref_lps, dim=0).detach().clone()  # (G, C) on cuda:1

        # 4. Router-only GRPO policy gradient + KL penalty (micro-batch 1 per rollout for low peak VRAM)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt.zero_grad(set_to_none=True)

        total_pg, total_kl = 0.0, 0.0
        for i in range(a.group_size):
            cur_lp = seq_token_logps(model, gen_ids[i : i + 1], attn_mask[i : i + 1], p_len)  # (1, C)
            m_i = comp_mask[i : i + 1].to(cur_lp.device)
            denom = m_i.sum().clamp(min=1.0)

            # Reverse-KL approximation per token: exp(ref - cur) - (ref - cur) - 1
            diff = (ref_lp[i : i + 1] - cur_lp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(diff) - diff - 1.0
            kl_loss = (kl_tok * m_i).sum() / denom

            # On-policy GRPO surrogate: -adv_i * mean(cur_lp) + kl_beta * kl_loss
            # (with detached importance ratio = 1 for single-step on-policy stability)
            pg_loss = -float(adv[i]) * ((cur_lp * m_i).sum() / denom)
            loss_i = (pg_loss + a.kl_beta * kl_loss) / a.group_size
            loss_i.backward()
            total_pg += float(pg_loss.item()) / a.group_size
            total_kl += float(kl_loss.item()) / a.group_size

        grad_norm = float(torch.nn.utils.clip_grad_norm_(gates, 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()

        row = {
            "step": step,
            "arena": pitem["arena"][:32],
            "r_mean": round(float(r_arr.mean()), 3),
            "r_max": round(float(r_arr.max()), 3),
            "dist": round(mean(d["dist"] for d in details), 3),
            "sky": round(mean(d["sky"] for d in details), 2),
            "div": round(mean(d["div"] for d in details), 3),
            "jargon": round(mean(d["jargon"] for d in details), 2),
            "bad": sum(d["bad"] for d in details),
            "kl": round(total_kl, 4),
            "gnorm": round(grad_norm, 3),
            "step_s": round(time.time() - ts, 1),
        }
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

        if step == 1 or step % 5 == 0 or step == a.grpo_steps:
            print(
                f"  [grpo {step:2d}/{a.grpo_steps}] r={row['r_mean']:+.3f}(max={row['r_max']:+.2f}) "
                f"dist={row['dist']:.2f} sky={row['sky']:+.2f} div={row['div']:.2f} J={row['jargon']:.1f} "
                f"bad={row['bad']}/{a.group_size} kl={row['kl']:.4f} gn={row['gnorm']:.2f} ({row['step_s']:.1f}s)",
                flush=True,
            )

        if step in (30, a.grpo_steps):
            ov = measure_router_overlap(model, tok, gates, ref_gates_cpu, probe_dental_q)
            model.eval()
            with torch.inference_mode():
                ed = tok([probe_dental_q, probe_neuro_q], return_tensors="pt", padding=True).to("cuda:0")
                g_out = model.generate(**ed, max_new_tokens=110, do_sample=True, temperature=0.8, pad_token_id=tok.pad_token_id)
                sd = truncate_notebook(tok.decode(g_out[0, ed["input_ids"].shape[1]:], skip_special_tokens=True))
                sn = truncate_notebook(tok.decode(g_out[1, ed["input_ids"].shape[1]:], skip_special_tokens=True))
            print(f"    >> ckpt step {step} router_shift={ov}", flush=True)
            print(f"    >> HELD-OUT DENTAL: {sd.replace(chr(10), ' ')[:200]}", flush=True)
            print(f"    >> HELD-OUT NEURO : {sn.replace(chr(10), ' ')[:200]}", flush=True)
            save_router_ckpt(
                gates,
                ckpt_dir / (f"router_step{step}.pt" if step < a.grpo_steps else "creative_router_gates.pt"),
                {"stage": "grpo", "step": step, **ov, **row},
            )

    print(f"\nCREATIVE_ROUTER_TRAIN_DONE total_min={(time.time()-t0)/60:.2f} -> {ckpt_dir / 'creative_router_gates.pt'}", flush=True)


if __name__ == "__main__":
    main()
