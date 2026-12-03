# -*- coding: utf-8 -*-
"""QLoRA (4-bit NF4) SFT for Qwen3-32B on one A800-80G.

Why: bf16 LoRA + DeepSpeed ZeRO-3 over 2x PCIe A800 was ~144 s/step
(≈456 tok/s, ~9 days). 4-bit single-GPU avoids all-gather traffic; the second
card stays free for eval. Quality is slightly below bf16 LoRA; use this for the
first domain arm, then optionally redo bf16 when more GPUs are available.

Launch:
  CUDA_VISIBLE_DEVICES=0 python -u ops/sft/train_lora_32b_qlora.py \
    --model /root/autodl-tmp/qwen3-32b --data /root/autodl-tmp/sft_data/train_chat.jsonl \
    --out /root/autodl-tmp/lora_qwen3_32b_qlora
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/qwen3-32b")
    ap.add_argument("--data", default="/root/autodl-tmp/sft_data/train_chat.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/lora_qwen3_32b_qlora")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("json", data_files=a.data, split="train")
    if a.max_rows:
        ds = ds.select(range(min(a.max_rows, len(ds))))

    def to_ids(row):
        text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        ids = tok(text, truncation=True, max_length=a.max_seq)["input_ids"]
        return {"input_ids": ids, "labels": list(ids)}

    ds = ds.map(to_ids, remove_columns=list(ds.column_names), num_proc=8, desc="tokenize")
    print(json.dumps({"rows": len(ds), "max_seq": a.max_seq}), flush=True)

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=qc,
                                                 device_map={"": 0}, trust_remote_code=True,
                                                 attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def collator(batch):
        mx = max(len(x["input_ids"]) for x in batch)
        pad = tok.pad_token_id
        input_ids = torch.tensor([[pad] * (mx - len(x["input_ids"])) + x["input_ids"] for x in batch])
        labels = torch.tensor([[-100] * (mx - len(x["labels"])) + x["labels"] for x in batch])
        attn = (input_ids != pad).long()
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        bf16=True,
        logging_steps=10,
        save_steps=1000,
        save_total_limit=2,
        warmup_steps=200,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        resume_from_checkpoint=a.resume or None,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    trainer.train(resume_from_checkpoint=a.resume or None)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    print("QLORA_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
