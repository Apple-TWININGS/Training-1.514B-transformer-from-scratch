# -*- coding: utf-8 -*-
"""QLoRA SFT on packed token blocks with 2-GPU DDP (no ZeRO all-gather).

Packing removes padding waste (chat rows are short; padded batches wasted ~9x
compute). DDP works because only LoRA params train; the 4-bit base is replicated
(20 GB/GPU), so no PCIe param all-gather like ZeRO-3.

Launch:
  torchrun --nproc_per_node=2 ops/sft/train_qlora_packed_ddp.py \
    --model /root/autodl-tmp/qwen3-32b --data /root/autodl-tmp/sft_data/packed_2048.bin \
    --out /root/autodl-tmp/lora_qwen3_32b_ddp --seq 2048
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)


class PackedDataset(torch.utils.data.Dataset):
    def __init__(self, path: str, seq: int):
        self.arr = np.memmap(path, dtype=np.int32, mode="r")
        self.seq = seq
        self.n = self.arr.size // seq

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = i * self.seq
        ids = torch.from_numpy(np.asarray(self.arr[s:s + self.seq]).astype(np.int64))
        return {"input_ids": ids, "labels": ids.clone()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/qwen3-32b")
    ap.add_argument("--data", default="/root/autodl-tmp/sft_data/packed_2048.bin")
    ap.add_argument("--out", default="/root/autodl-tmp/lora_qwen3_32b_ddp")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--no-gc", action="store_true")
    ap.add_argument("--local_rank", type=int, default=-1)
    a = ap.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", a.local_rank))
    torch.cuda.set_device(local_rank)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=qc,
                                                 device_map={"": local_rank},
                                                 trust_remote_code=True,
                                                 attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not a.no_gc)
    model.config.use_cache = False
    if not a.no_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    if local_rank == 0:
        model.print_trainable_parameters()

    ds = PackedDataset(a.data, a.seq)
    if local_rank == 0:
        print(json.dumps({"blocks": len(ds), "seq": a.seq}), flush=True)

    def collator(batch):
        return {"input_ids": torch.stack([b["input_ids"] for b in batch]),
                "labels": torch.stack([b["labels"] for b in batch])}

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
        save_steps=200,
        save_total_limit=2,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        gradient_checkpointing=not a.no_gc,
        ddp_find_unused_parameters=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    trainer.train()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    print("PACKED_QLORA_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
