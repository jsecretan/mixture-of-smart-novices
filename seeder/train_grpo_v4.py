"""Stage 3 (v4): Anti-Cliché + Anti-Jargon-Stacking + Anti-Repetition GRPO on `Qwen3-14B-Base` Seeder v4.

Upgrades over `train_grpo_v2.py`:
  1. Direct Jargon-Stacking Penalty (`-0.55 * max(0, novel_jargon - 1)`): counts unique sci-fi /
     exotic-materials buzzwords NOT present in the user's prompt so the policy CANNOT game embedding
     escape by piling on `piezoelectric + nanocrystal + plasma + hydrogel`.
  2. Single-Mechanism Discipline: penalizes multi-idea lists (`1. ... 2. ... 3. ...` or `Concept 2`),
     excessive rambling (`> 230` words), and explicit pseudoscience red flags (`reverses the second law`,
     `piezoelectric enamel`, `inverse caloric`, `perpetual motion`).
  3. Retains cross-prompt anti-repetition buffer, `CHATBOT_REFLEX_RE`, and low Skywork coherence floor (`0.45`).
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SEEDER_DIR = Path(__file__).resolve().parent
ROUND3_DIR = SEEDER_DIR.parent
sys.path.insert(0, str(ROUND3_DIR))

from eval_harness import eval_mcq_model  # noqa: E402
from naive_service import is_bad_seed  # noqa: E402
from runner import generate_batch  # noqa: E402
from seeder.seeder_service import TECH_JARGON_RE  # noqa: E402
from seeder.synth_corpus_v4 import PSEUDOSCIENCE_RE  # noqa: E402
from seeder.train_grpo import LocalNoveltyReward, compute_token_logps  # noqa: E402
from seeder.train_grpo_v2 import CHATBOT_REFLEX_RE  # noqa: E402
from seeder.train_sft import merge_lora_on_cpu, merge_qlora_adapter_into_bf16_cpu  # noqa: E402

MULTI_IDEA_RE = re.compile(r"(?:\n\s*2\.\s|\b(?:idea|concept|proposal|option)\s*2\b|\nRequest:)", re.I)


class ParsimoniousAntiClicheReward(LocalNoveltyReward):
    """Anti-cliché + cross-prompt anti-repetition + anti-jargon-stacking + soundness guard reward."""

    def __init__(self, device="cuda:1", history_size=180, skywork_w=0.45, jargon_w=0.55):
        super().__init__(device=device)
        self.history = deque(maxlen=history_size)
        self.skywork_w = skywork_w
        self.jargon_w = jargon_w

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
            bad = is_bad_seed(resp) or n_words < 60
            sim_cliche = float(vecs[i] @ cliche_vec)
            sim_prob = float(vecs[i] @ prob_vec)
            escape = 1.0 - sim_cliche
            rel = float(np.clip(sim_prob, 0.25, 0.80))
            div = float((G - float(sim_mat[i].sum())) / max(1, G - 1))
            q_sig = 1.0 / (1.0 + math.exp(-sky[i] / 3.5))

            x_sim = float((other_mat @ vecs[i]).max()) if other_mat is not None else 0.0
            x_pen = max(0.0, x_sim - 0.62)

            hits = sum(1 for ct in cliche_terms if re.search(r"\b" + re.escape(ct) + r"\b", resp, re.I))
            hit_frac = hits / max(1, min(6, len(cliche_terms)))

            # Count novel tech buzzwords NOT in the user's prompt
            resp_jargon = {m.group(0).lower() for m in TECH_JARGON_RE.finditer(resp)} - prompt_jargon
            n_jargon = len(resp_jargon)
            j_pen = self.jargon_w * max(0, n_jargon - 1)

            r = (
                2.0 * escape
                + 1.3 * rel
                + 0.9 * div
                + self.skywork_w * q_sig
                - 1.6 * hit_frac
                - 2.2 * x_pen
                - j_pen
            )
            if bad:
                r -= 3.0
            if CHATBOT_REFLEX_RE.search(resp[:360]):
                r -= 2.0
            if PSEUDOSCIENCE_RE.search(resp):
                r -= 2.0
            if MULTI_IDEA_RE.search(resp):
                r -= 1.2
            if n_words < 90:
                r -= 0.4
            elif n_words > 235:
                r -= 0.4

            rewards.append(r)
            details.append({
                "r": round(r, 3), "esc": round(escape, 3), "rel": round(rel, 3),
                "div": round(div, 3), "sky": round(sky[i], 2), "xsim": round(x_sim, 3),
                "jargon": n_jargon, "hits": hits, "bad": int(bad),
            })

        order = np.argsort(-np.asarray(rewards))
        added = 0
        for idx in order:
            if not details[idx]["bad"]:
                self.history.append((pid, vecs[idx]))
                added += 1
                if added >= 2:
                    break
        return rewards, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", default="/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/sft_merged")
    ap.add_argument("--prompts", default=str(SEEDER_DIR / "data_v4" / "grpo_prompts.jsonl"))
    ap.add_argument("--out-dir", default="/home/jimmy/code/creative-toolkit/models/seeder_14b_v4/grpo_merged")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=240)
    ap.add_argument("--temperature", type=float, default=0.92)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--skywork-w", type=float, default=0.45)
    ap.add_argument("--jargon-w", type=float, default=0.55)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=404)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if (out_dir / "config.json").exists() and not a.rebuild:
        print(f"[stage3-grpo-v4] Already exists at {out_dir}, skipping.", flush=True)
        return

    t0 = time.time()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)

    print(
        f"=== Stage 3 (v4): Parsimonious Anti-Cliché GRPO on {a.sft_model} "
        f"({a.steps} steps, 4bit={a.load_4bit}, sky_w={a.skywork_w}, jargon_w={a.jargon_w}) ===",
        flush=True,
    )
    prompt_bank = [json.loads(l) for l in open(a.prompts) if l.strip()]
    rewarder = ParsimoniousAntiClicheReward(device="cuda:1", history_size=180, skywork_w=a.skywork_w, jargon_w=a.jargon_w)

    tok = AutoTokenizer.from_pretrained(a.sft_model)
    tok.padding_side = "left"
    load_kw = dict(device_map="auto", max_memory={0: "12.5GiB", 1: "8.5GiB"})
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    else:
        load_kw["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(a.sft_model, **load_kw)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(model, lcfg)
    peft_model.print_trainable_parameters()

    train_params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(train_params, lr=a.lr, weight_decay=0.01)
    input_dev = next(peft_model.parameters()).device

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    metrics_fh = open(out_dir.parent / f"{out_dir.name}_grpo_metrics.jsonl", "w")

    for step in range(1, a.steps + 1):
        item = rng.choice(prompt_bank)
        p_txt = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True)
        enc = tok([p_txt] * a.group_size, return_tensors="pt", padding=True).to(input_dev)
        p_len = enc["input_ids"].shape[1]

        peft_model.eval()
        peft_model.gradient_checkpointing_disable()
        peft_model.config.use_cache = True
        with torch.inference_mode():
            gen = peft_model.generate(
                **enc, max_new_tokens=a.max_new, do_sample=True, temperature=a.temperature,
                top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        comp_seqs, responses = [], []
        for gi in range(a.group_size):
            seq = gen[gi]
            comp = seq[p_len:]
            eos_pos = (comp == tok.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_pos) > 0:
                seq = seq[: p_len + int(eos_pos[0].item()) + 1]
            comp_seqs.append(seq.detach().clone())
            responses.append(tok.decode(seq[p_len:], skip_special_tokens=True).strip())

        rewards, details = rewarder.score_group(item, responses)
        r_arr = np.asarray(rewards, dtype=np.float32)
        if float(r_arr.std()) < 1e-4:
            continue
        advs = (r_arr - float(r_arr.mean())) / (float(r_arr.std()) + 1e-6)

        ref_lps = []
        with torch.inference_mode():
            with peft_model.disable_adapter():
                for seq in comp_seqs:
                    ref_lps.append(None if len(seq) <= p_len + 2 else compute_token_logps(peft_model, seq, p_len).detach())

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
            "mean_esc": round(float(np.mean([d["esc"] for d in details])), 3),
            "mean_rel": round(float(np.mean([d["rel"] for d in details])), 3),
            "mean_div": round(float(np.mean([d["div"] for d in details])), 3),
            "mean_xsim": round(float(np.mean([d["xsim"] for d in details])), 3),
            "mean_jargon": round(float(np.mean([d["jargon"] for d in details])), 2),
            "mean_sky": round(float(np.mean([d["sky"] for d in details])), 2),
            "bad_n": sum(d["bad"] for d in details),
            "kl": round(total_kl / max(1, valid_g), 4),
        }
        metrics_fh.write(json.dumps(row) + "\n")
        metrics_fh.flush()
        if step % 15 == 0 or step == 1 or step == a.steps:
            print(
                f"  [GRPO-v4 {step:3d}/{a.steps}] R={row['mean_r']:+.3f} | esc={row['mean_esc']:.3f} "
                f"rel={row['mean_rel']:.3f} div={row['mean_div']:.3f} xsim={row['mean_xsim']:.3f} "
                f"j={row['mean_jargon']:.2f} sky={row['mean_sky']:+.2f} bad={row['bad_n']}/{a.group_size} "
                f"kl={row['kl']:.4f} ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

    metrics_fh.close()
    del opt, rewarder
    for p in train_params:
        p.grad = None
    torch.cuda.empty_cache()

    peft_model.gradient_checkpointing_disable()
    peft_model.config.use_cache = True
    peft_model.eval()
    mcq = eval_mcq_model(peft_model, tok, topic="dental", n_general=60)
    print(f"\n[GRPO-v4 SANITY] MCQ gen={mcq['general']['acc']:.3f} ({mcq['general']['margin']:+.2f})", flush=True)
    for sp in [
        "Can you help me invent something to clean between my teeth?",
        "Meetings at my company run long and decide little. Can you help me invent a way to fix this?",
        "How can we keep groceries cold during a power outage without a generator?",
    ]:
        ans = generate_batch(peft_model, tok, sp, n=1, max_new=240, temperature=0.85, seed=0)[0]
        print(f"  SAMPLE [{sp[:45]}...]:\n    {ans[:300].replace(chr(10), ' ')}", flush=True)

    if a.load_4bit:
        adapter_dir = out_dir.parent / f"{out_dir.name}_lora"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(adapter_dir)
        del peft_model, model
        gc.collect()
        torch.cuda.empty_cache()
        merge_qlora_adapter_into_bf16_cpu(a.sft_model, adapter_dir, tok, out_dir)
    else:
        base_model = merge_lora_on_cpu(peft_model)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_model.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)

    json.dump(
        {"sft_model": a.sft_model, "steps": a.steps, "skywork_w": a.skywork_w, "jargon_w": a.jargon_w,
         "load_4bit": a.load_4bit, "mcq": mcq, "train_min": round((time.time() - t0) / 60, 2)},
        open(out_dir / "grpo_meta.json", "w"), indent=2,
    )
    print(f"STAGE3_V4_GRPO_DONE total_min={(time.time()-t0)/60:.2f}", flush=True)


if __name__ == "__main__":
    main()
