"""Stage 2 (CECP): Warm-Start SFT + Cliché-Escaping Anti-Jargon GRPO for `Qwen/Qwen3-8B` Creative Primer.

Architecture & VRAM budget on 2x 16 GB RTX 5070 Ti:
  - GPU 0 (~7.0 GB): Policy `Qwen/Qwen3-8B` (4-bit NF4 + LoRA r=32).
      * Adapter ENABLED  -> Primer policy `pi_CECP(p | x)` generating 2-4 sentence reframing primers!
      * Adapter DISABLED -> Exact Frozen Responder `pi_resp(y | x, p)` AND exact frozen reference logprobs!
      * ZERO second copy of `Qwen3-8B` needed in VRAM!
  - GPU 1 (~4.6 GB): `Qwen3-Embedding-0.6B` + `Skywork-Reward-V2-Qwen3-1.7B` local reward suite.

Composite 100% local reward R(x, p_i, y_i) per rollout in group G=6:
  + 2.2 * (1 - cos(e(y_i), mu_cliche(x)))    # explicit domain-cliché escape!
  + 1.4 * clip(cos(e(y_i), e(x)), 0.25, 0.80)# stay causally anchored on the user's real goal!
  + 1.0 * D_resp(y_i)                        # within-group response diversity!
  + 0.5 * D_primer(p_i)                      # within-group primer diversity!
  + 0.5 * sigmoid(skywork(x, y_i) / 3.5)     # coherence & engineering quality floor (low weight: no RLHF trap!)
  - 1.8 * cliche_hit_frac(y_i)               # punish explicit cliché fallbacks!
  - 2.0 * max(0, cross_prompt_sim(y_i)-0.62) # rolling 180-rollout cross-prompt anti-repetition (anti-PCM/catechol)!
  - 0.55 * max(0, novel_jargon(y_i) - 1)     # punish sci-fi buzzword stacking in responder output!
  - 2.5 * primer_violation(p_i)              # enforce pure 2-4 sentence process guidance (no product naming/jargon)!
"""
import argparse
import gc
import json
import math
import random
import re
import sys
import time
from collections import deque
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PRIMER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = PRIMER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from naive_service import is_bad_seed  # noqa: E402
from primer.synth_primers import (  # noqa: E402
    CECP_PRIMER_PROMPT,
    GENERIC_FLUFF_RE,
    PRODUCT_LEAK_RE,
    THIRD_PARTY_RE,
)
from runner import format_chat, generate_batch  # noqa: E402
from seeder.seeder_service import TECH_JARGON_RE, count_jargon  # noqa: E402
from seeder.synth_corpus import unload_ollama  # noqa: E402
from seeder.synth_corpus_v4 import PSEUDOSCIENCE_RE  # noqa: E402
from seeder.train_grpo import LocalNoveltyReward, compute_token_logps  # noqa: E402
from seeder.train_grpo_v2 import CHATBOT_REFLEX_RE  # noqa: E402

RESPONDER_PROMPT = """{q}

Propose ONE concrete, physically or logically sound, single-principle invention answering this request in one concise paragraph (100-170 words). Explain clearly how the single core mechanism works in plain language without buzzword stacking.

Before you answer, quietly take this guidance into account: {primer}

Your highest priority is to answer the request. Do not mention or refer to the guidance."""


class CECPReward(LocalNoveltyReward):
    """Evaluates (primer, responder_output) pairs for cliché escape, causal relevance, diversity, & anti-stacking."""

    def __init__(self, device="cuda:1", history_size=180, skywork_w=0.50, jargon_w=0.55):
        super().__init__(device=device)
        self.history = deque(maxlen=history_size)
        self.skywork_w = skywork_w
        self.jargon_w = jargon_w

    def score_group(self, prompt_item, primers, responses):
        pid = prompt_item["id"]
        prompt = prompt_item["prompt"]
        prob_vec = np.asarray(prompt_item["prob_vec"], dtype=np.float32)
        cliche_vec = np.asarray(prompt_item["cliche_vec"], dtype=np.float32)
        cliche_terms = [t for t in prompt_item.get("cliche_terms", []) if len(t.strip()) >= 4]
        prompt_jargon = {m.group(0).lower() for m in TECH_JARGON_RE.finditer(prompt)}

        y_vecs = self.embed(responses)
        p_vecs = self.embed(primers)
        sky = self.skywork_scores(prompt, responses)
        y_sim = y_vecs @ y_vecs.T
        p_sim = p_vecs @ p_vecs.T
        G = len(responses)

        other_vecs = [v for (hpid, v) in self.history if hpid != pid]
        other_mat = np.asarray(other_vecs, dtype=np.float32) if other_vecs else None

        rewards, details = [], []
        for i, (prim, resp) in enumerate(zip(primers, responses)):
            p_words = len(prim.split())
            r_words = len(resp.split())

            # Process-not-product primer checks
            p_viol = (
                p_words < 28 or p_words > 135
                or bool(THIRD_PARTY_RE.search(prim))
                or bool(PRODUCT_LEAK_RE.search(prim))
                or bool(GENERIC_FLUFF_RE.search(prim))
                or count_jargon(prim) > 0
            )
            bad_resp = is_bad_seed(resp) or r_words < 55

            escape = 1.0 - float(y_vecs[i] @ cliche_vec)
            rel = float(np.clip(float(y_vecs[i] @ prob_vec), 0.25, 0.80))
            div_y = float((G - float(y_sim[i].sum())) / max(1, G - 1))
            div_p = float((G - float(p_sim[i].sum())) / max(1, G - 1))
            q_sig = 1.0 / (1.0 + math.exp(-sky[i] / 3.5))

            x_sim = float((other_mat @ y_vecs[i]).max()) if other_mat is not None else 0.0
            x_pen = max(0.0, x_sim - 0.62)

            hits = sum(1 for ct in cliche_terms if re.search(r"\b" + re.escape(ct) + r"\b", resp, re.I))
            hit_frac = hits / max(1, min(6, len(cliche_terms)))

            resp_jargon = {m.group(0).lower() for m in TECH_JARGON_RE.finditer(resp)} - prompt_jargon
            n_jargon = len(resp_jargon)
            j_pen = self.jargon_w * max(0, n_jargon - 1)

            r = (
                2.2 * escape
                + 1.4 * rel
                + 1.0 * div_y
                + 0.5 * div_p
                + self.skywork_w * q_sig
                - 1.8 * hit_frac
                - 2.0 * x_pen
                - j_pen
            )
            if p_viol:
                r -= 2.5
            if bad_resp:
                r -= 3.0
            if CHATBOT_REFLEX_RE.search(resp[:320]):
                r -= 1.8
            if PSEUDOSCIENCE_RE.search(resp):
                r -= 2.0

            rewards.append(r)
            details.append({
                "r": round(r, 3), "esc": round(escape, 3), "rel": round(rel, 3),
                "div_y": round(div_y, 3), "div_p": round(div_p, 3), "xsim": round(x_sim, 3),
                "j": n_jargon, "sky": round(sky[i], 2), "p_viol": int(p_viol), "bad": int(bad_resp),
            })

        order = np.argsort(-np.asarray(rewards))
        added = 0
        for idx in order:
            if not details[idx]["bad"]:
                self.history.append((pid, y_vecs[idx]))
                added += 1
                if added >= 2:
                    break
        return rewards, details


def warm_sft(peft_model, tok, sft_path, epochs=2, bs=4, grad_accum=4, lr=1.5e-4, max_len=384):
    """Fast 3-minute warm-start SFT on ~450 gold assumption-breaking primers so GRPO starts sharp!"""
    rows = [json.loads(l) for l in open(sft_path) if l.strip()]
    encoded = []
    for r in rows:
        p_txt = format_chat(tok, r["prompt"])
        r_txt = r["response"].strip() + tok.eos_token
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        r_ids = tok(r_txt, add_special_tokens=False)["input_ids"]
        if len(p_ids) < max_len - 24 and len(r_ids) >= 16:
            r_ids = r_ids[: max_len - len(p_ids)]
            encoded.append((p_ids + r_ids, [0] * len(p_ids) + [1] * len(r_ids)))

    rng = random.Random(42)
    train_params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(train_params, lr=lr, weight_decay=0.01)
    dev = next(peft_model.parameters()).device
    total_steps = max(1, (len(encoded) // bs * epochs) // grad_accum)
    print(f"[cecp-sft] Warm-start SFT on {len(encoded)} gold primers ({epochs} epochs, {total_steps} opt steps)...", flush=True)

    peft_model.config.use_cache = False
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.train()
    t0, step, acc, hist = time.time(), 0, 0.0, []
    for ep in range(1, epochs + 1):
        rng.shuffle(encoded)
        for mi in range(0, len(encoded) - bs + 1, bs):
            batch = encoded[mi : mi + bs]
            mx = max(len(x[0]) for x in batch)
            ids = torch.full((bs, mx), tok.pad_token_id, dtype=torch.long, device=dev)
            attn = torch.zeros((bs, mx), dtype=torch.long, device=dev)
            mask = torch.zeros((bs, mx), dtype=torch.bool, device=dev)
            for bi, (seq, m) in enumerate(batch):
                L = len(seq)
                ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=dev)
                attn[bi, :L] = 1
                mask[bi, :L] = torch.tensor(m, dtype=torch.bool, device=dev)
            out = peft_model(input_ids=ids, attention_mask=attn, use_cache=False)
            loss = F.cross_entropy(out.logits[:, :-1][mask[:, 1:]].float(), ids[:, 1:][mask[:, 1:]])
            (loss / grad_accum).backward()
            acc += loss.item()
            del out
            if ((mi // bs) + 1) % grad_accum == 0:
                step += 1
                cur_lr = lr * min(1.0, step / max(5, total_steps * 0.1)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total_steps)))
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                hist.append(acc / grad_accum)
                acc = 0.0
                if step % 15 == 0 or step == total_steps:
                    print(f"  [sft ep {ep}/{epochs} step {step:3d}/{total_steps}] loss={hist[-1]:.3f} ({(time.time()-t0)/60:.1f}m)", flush=True)
    del opt
    for p in train_params:
        p.grad = None
    torch.cuda.empty_cache()
    print(f"[cecp-sft] Done in {(time.time()-t0)/60:.1f}m (final loss={hist[-1]:.3f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--sft-data", default=str(PRIMER_DIR / "data" / "sft_primers.jsonl"))
    ap.add_argument("--prompts", default=str(ROUND3_DIR / "seeder" / "data_v4" / "grpo_prompts.jsonl"))
    ap.add_argument("--out-dir", default="/home/jimmy/code/creative-toolkit/models/cecp_primer_8b")
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--skywork-w", type=float, default=0.50)
    ap.add_argument("--jargon-w", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    grpo_lora_dir = out_dir / "grpo_lora"
    if (grpo_lora_dir / "adapter_config.json").exists() and not a.rebuild:
        print(f"[cecp-train] Already exists at {grpo_lora_dir}, skipping.", flush=True)
        return

    unload_ollama("qwen3.8:27b")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    base = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=qcfg, device_map={"": 0})
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    sft_lora_dir = out_dir / "sft_lora"
    if (sft_lora_dir / "adapter_config.json").exists() and not a.rebuild:
        print(f"[cecp-train] Loading cached warm-start SFT LoRA from {sft_lora_dir}...", flush=True)
        peft_model = PeftModel.from_pretrained(base, str(sft_lora_dir), adapter_name="default", is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_model = get_peft_model(base, lcfg)
        peft_model.print_trainable_parameters()
        warm_sft(peft_model, tok, a.sft_data, epochs=a.sft_epochs)
        sft_lora_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(sft_lora_dir)

    # Load frozen "sft_ref" adapter (~80 MB) on the same 4-bit base for EXACT SFT->GRPO KL regularization!
    # Meanwhile `disable_adapter()` still exposes the exact frozen base `Qwen/Qwen3-8B` responder!
    peft_model.load_adapter(str(sft_lora_dir), adapter_name="sft_ref", is_trainable=False)
    peft_model.set_adapter("default")
    for n, p in peft_model.named_parameters():
        if "sft_ref" in n:
            p.requires_grad = False

    # Load reward models on GPU 1 (~4.6 GB) while GPU 0 runs Policy + SFT Ref + Frozen Responder!
    prompt_bank = [json.loads(l) for l in open(a.prompts) if l.strip()]
    rewarder = CECPReward(device="cuda:1", history_size=180, skywork_w=a.skywork_w, jargon_w=a.jargon_w)

    train_params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(train_params, lr=a.lr, weight_decay=0.01)
    dev = next(peft_model.parameters()).device
    metrics_fh = open(out_dir / "grpo_metrics.jsonl", "w")

    print(f"\n=== Stage 2 (CECP): Cliché-Escaping Anti-Jargon GRPO ({a.steps} steps, G={a.group_size}) ===", flush=True)
    for step in range(1, a.steps + 1):
        item = rng.choice(prompt_bank)
        q = item["prompt"]
        p_txt = format_chat(tok, CECP_PRIMER_PROMPT.format(q=q))
        enc = tok([p_txt] * a.group_size, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        p_len = enc["input_ids"].shape[1]

        # 1. Sample G primers from trainable policy pi_CECP (adapter ENABLED)
        peft_model.eval()
        peft_model.gradient_checkpointing_disable()
        peft_model.config.use_cache = True
        with torch.inference_mode():
            gen_p = peft_model.generate(
                **enc, max_new_tokens=160, do_sample=True, temperature=0.95, top_p=0.92,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        comp_seqs, primers = [], []
        for gi in range(a.group_size):
            seq = gen_p[gi]
            comp = seq[p_len:]
            eos_pos = (comp == tok.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_pos) > 0:
                seq = seq[: p_len + int(eos_pos[0].item()) + 1]
            comp_seqs.append(seq.detach().clone())
            primers.append(tok.decode(seq[p_len:], skip_special_tokens=True).strip())

        # 2. Run EXACT Frozen Qwen3-8B Responder (adapter DISABLED!) on all G primers in one batch!
        resp_chats = [format_chat(tok, RESPONDER_PROMPT.format(q=q, primer=pr)) for pr in primers]
        r_enc = tok(resp_chats, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        r_len = r_enc["input_ids"].shape[1]
        with torch.inference_mode():
            with peft_model.disable_adapter():
                gen_r = peft_model.generate(
                    **r_enc, max_new_tokens=220, do_sample=True, temperature=0.85, top_p=0.92,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
        responses = [t.strip() for t in tok.batch_decode(gen_r[:, r_len:], skip_special_tokens=True)]

        # 3. Compute local Cliché-Escaping Anti-Jargon reward on (primers, responses)
        rewards, details = rewarder.score_group(item, primers, responses)
        r_arr = np.asarray(rewards, dtype=np.float32)
        if float(r_arr.std()) < 1e-4:
            continue
        advs = (r_arr - float(r_arr.mean())) / (float(r_arr.std()) + 1e-6)

        # 4. Exact frozen SFT reference logprobs ("sft_ref") for KL regularization
        ref_lps = []
        peft_model.set_adapter("sft_ref")
        with torch.inference_mode():
            for seq in comp_seqs:
                ref_lps.append(None if len(seq) <= p_len + 2 else compute_token_logps(peft_model, seq, p_len).detach())
        peft_model.set_adapter("default")

        # 5. GRPO policy gradient update on primer completion tokens
        peft_model.config.use_cache = False
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peft_model.train()
        lr = a.lr * min(1.0, step / 15.0) * 0.5 * (1.0 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr

        total_kl, valid_g = 0.0, 0
        for seq, adv, r_lp in zip(comp_seqs, advs, ref_lps):
            if r_lp is None:
                continue
            cur_lp = compute_token_logps(peft_model, seq, p_len)
            r_lp = r_lp.to(cur_lp.device)
            log_ratio = (r_lp - cur_lp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
            loss = (-(float(adv) * cur_lp).mean() + a.kl_beta * kl_tok.mean()) / a.group_size
            loss.backward()
            total_kl += kl_tok.mean().item()
            valid_g += 1

        if valid_g > 0:
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
        opt.zero_grad(set_to_none=True)

        row = {
            "step": step,
            "mean_r": round(float(r_arr.mean()), 3),
            "esc": round(float(np.mean([d["esc"] for d in details])), 3),
            "rel": round(float(np.mean([d["rel"] for d in details])), 3),
            "div_y": round(float(np.mean([d["div_y"] for d in details])), 3),
            "div_p": round(float(np.mean([d["div_p"] for d in details])), 3),
            "xsim": round(float(np.mean([d["xsim"] for d in details])), 3),
            "j": round(float(np.mean([d["j"] for d in details])), 2),
            "sky": round(float(np.mean([d["sky"] for d in details])), 2),
            "p_viol": sum(d["p_viol"] for d in details),
            "bad": sum(d["bad"] for d in details),
            "kl": round(total_kl / max(1, valid_g), 4),
        }
        metrics_fh.write(json.dumps(row) + "\n")
        metrics_fh.flush()
        if step % 15 == 0 or step == 1 or step == a.steps:
            print(
                f"  [CECP {step:3d}/{a.steps}] R={row['mean_r']:+.3f} | esc={row['esc']:.3f} rel={row['rel']:.3f} "
                f"divY={row['div_y']:.3f} divP={row['div_p']:.3f} xsim={row['xsim']:.3f} j={row['j']:.2f} "
                f"sky={row['sky']:+.2f} pv={row['p_viol']}/{a.group_size} kl={row['kl']:.4f} ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

    metrics_fh.close()
    grpo_lora_dir.mkdir(parents=True, exist_ok=True)
    peft_model.set_adapter("default")
    peft_model.save_pretrained(grpo_lora_dir, selected_adapters=["default"])
    tok.save_pretrained(grpo_lora_dir)

    # Print quick qualitative sanity primers on unseen held-out prompts
    peft_model.eval()
    peft_model.gradient_checkpointing_disable()
    peft_model.config.use_cache = True
    print("\n=== CECP Sanity Primers (Held-Out Prompts) ===", flush=True)
    for sp in [
        "Can you help me invent something to clean between my teeth?",
        "Can you help me invent a way to prevent lithium-ion e-bike batteries from causing fatal apartment fires while charging indoors?",
        "Meetings at my company run long and decide little. Can you help me invent a way to fix this?",
    ]:
        pr = generate_batch(peft_model, tok, CECP_PRIMER_PROMPT.format(q=sp), n=1, max_new=160, temperature=0.9, seed=0)[0]
        print(f"  Q: {sp[:70]}...\n  P: {pr.replace(chr(10), ' ')}\n", flush=True)

    json.dump({"base_model": a.base_model, "steps": a.steps, "lora_r": a.lora_r, "train_min": round((time.time()-t0)/60, 2)},
              open(out_dir / "cecp_meta.json", "w"), indent=2)
    print(f"CECP_STAGE2_DONE total_min={(time.time()-t0)/60:.2f} -> {grpo_lora_dir}", flush=True)


if __name__ == "__main__":
    main()
