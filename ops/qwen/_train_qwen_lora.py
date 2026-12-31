# -*- coding: utf-8 -*-
"""LoRA SFT for the Qwen2.5-1.5B comfort project (2026-12-30).

Input:  JSONL with {"prompt", "answer"} (built by _build_qwen_story_data.py or
        by the math / translation / code builders).
Output: a PEFT LoRA adapter directory + train.log + train.summary.json.

Training is plain bf16 (no quantization), answer-only loss, ChatML template.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_examples(path: str, tokenizer, max_seq: int, min_answer_tokens: int = 8):
    rows = []
    skipped = {"short": 0, "long": 0, "bad": 0}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            skipped["bad"] += 1
            continue
        p = str(r.get("prompt", "")).strip()
        a = str(r.get("answer", "")).strip()
        if not p or not a:
            skipped["bad"] += 1
            continue
        msgs = [{"role": "user", "content": p}]

        def _ids(x):
            # transformers 5.x returns BatchEncoding; older versions a list[int]
            return list(x["input_ids"]) if hasattr(x, "keys") else list(x)

        prompt_ids = _ids(tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
        full_ids = _ids(tokenizer.apply_chat_template(
            msgs + [{"role": "assistant", "content": a}], add_generation_prompt=False, tokenize=True))
        if full_ids[:len(prompt_ids)] != prompt_ids:
            skipped["bad"] += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        n_ans = len(full_ids) - len(prompt_ids)
        if n_ans < min_answer_tokens:
            skipped["short"] += 1
            continue
        if len(full_ids) > max_seq:
            skipped["long"] += 1
            continue
        rows.append({"input_ids": full_ids, "labels": labels, "n_ans": n_ans,
                     "n_prompt": len(prompt_ids), "tag": r.get("tag", "")})
    return rows, skipped


def collate(batch, pad_id: int):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return (torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = epochs-based")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log(f"load {a.base}")
    tokenizer = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model = model.to("cuda")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"lora r={a.lora_r} alpha={a.lora_alpha} trainable={trainable:,} ({trainable/total*100:.2f}%)")

    rows, skipped = build_examples(a.data, tokenizer, a.max_seq)
    log(f"data rows={len(rows)} skipped={skipped} avg_ans_tok={sum(r['n_ans'] for r in rows)/max(1,len(rows)):.0f} max_total={max(len(r['input_ids']) for r in rows)}")
    if not rows:
        raise SystemExit("no usable rows")
    steps_per_epoch = math.ceil(len(rows) / a.batch)
    total_steps = a.max_steps or int(round(steps_per_epoch * a.epochs))
    log(f"batch={a.batch} steps/epoch={steps_per_epoch} total_steps={total_steps} lr={a.lr}")

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    warmup = max(1, int(total_steps * a.warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup:
            return a.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        # cosine to 10% of peak lr
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    model.train()
    t0 = time.time()
    step, tokens_seen, loss_sum, loss_n = 0, 0, 0.0, 0
    while step < total_steps:
        order = list(range(len(rows)))
        random.shuffle(order)
        for i in range(0, len(order), a.batch):
            if step >= total_steps:
                break
            batch = [rows[j] for j in order[i:i + a.batch]]
            ids, labels, attn = collate(batch, tokenizer.pad_token_id)
            ids, labels, attn = ids.cuda(), labels.cuda(), attn.cuda()
            lr = lr_at(step)
            for g in optim.param_groups:
                g["lr"] = lr
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            loss = out.loss
            (loss / 1.0).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            ntok = int((labels != -100).sum().item())
            tokens_seen += ntok
            loss_sum += float(loss.item())
            loss_n += 1
            if step % a.log_every == 0 or step == total_steps:
                dt = time.time() - t0
                log(f"step {step}/{total_steps} loss {loss_sum/loss_n:.4f} lr {lr:.2e} ans_tok/s {tokens_seen/max(dt,1e-9):,.0f} elapsed {dt/60:.1f}m")
                loss_sum, loss_n = 0.0, 0
        if step >= total_steps:
            break

    model.save_pretrained(a.out)
    tokenizer.save_pretrained(a.out)
    summary = {"base": a.base, "data": a.data, "out": a.out, "rows": len(rows), "skipped": skipped,
               "steps": step, "epochs": round(step / steps_per_epoch, 3), "lr": a.lr,
               "batch": a.batch, "max_seq": a.max_seq, "lora_r": a.lora_r, "lora_alpha": a.lora_alpha,
               "trainable_params": trainable, "answer_tokens_seen": tokens_seen,
               "elapsed_sec": round(time.time() - t0, 1)}
    (json_dump := json.dumps(summary, ensure_ascii=False, indent=2))
    open(os.path.join(a.out, "train.summary.json"), "w", encoding="utf-8").write(json_dump)
    log("DONE " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
