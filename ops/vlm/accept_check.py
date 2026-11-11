# -*- coding: utf-8 -*-
"""视觉训练的文字能力验收闸（2026-11-12）

用途：阶段②（投影 + LoRA）每 5k 步跑一次，判断「装视觉有没有把文字能力弄坏」。

三项指标 + 阈值（相对基线）：
  ① 纯文本 val loss     允许 +3%
  ② distinct3（多样性）  允许 −0.01
  ③ rep_span_pct（复读） 允许 +1.0 个百分点
任一越线 → 退出码 1（上层脚本可据此回滚 LoRA）

用法：
  # 训练前先记录基线（在 SFT 成品上跑一次）
  python ops/vlm/accept_check.py --ckpt /root/.../sft_I.pt --mode baseline \
      --out /root/monitor/accept/baseline_I.json

  # 训练中/训练后验收
  python ops/vlm/accept_check.py --ckpt /root/.../sft_I.pt --lora /root/.../lora.pt \
      --mode candidate --baseline /root/monitor/accept/baseline_I.json

注意：评测必须**暂停训练**（并发跑会让 rep_span 虚高约 3 倍，2026-11-11 已实测）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/repo")

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
CJK = re.compile(r"[\u4e00-\u9fff]")
PROMPTS = [
    "请用一句话说明什么是内部控制。",
    "合同违约责任一般怎么写？",
    "企业年度审计的重点是什么？",
    "请解释一下什么是关联交易。",
    "写一段关于风险管理的说明。",
    "什么是增值税进项税额抵扣？",
    "请说明董事会秘书的职责。",
    "如何判断一笔支出是否合规？",
    "简述预算管理的基本流程。",
    "什么是内部控制五要素？",
]


#: ── 指标 ────────────────────────────────────────────────
def distinct3(texts):
    grams, tot = set(), 0
    for t in texts:
        for i in range(len(t) - 2):
            grams.add(t[i:i + 3])
            tot += 1
    return len(grams) / max(1, tot)


def rep_span_pct(texts, min_len=8):
    """最长重复子串占全文比例（粗粒度复读检测）。"""
    bad = tot = 0
    for t in texts:
        n = len(t)
        if n < 40:
            continue
        tot += 1
        #: 找长度 ≥ min_len 的重复片段
        best = 0
        for L in (8, 12, 16, 24):
            for i in range(0, n - L):
                if t.find(t[i:i + L], i + 1) != -1:
                    best = max(best, L)
                    break
            if best:
                break
        if best >= min_len:
            bad += 1
    return 100.0 * bad / max(1, tot)


def blank_pct(texts):
    return 100.0 * sum(1 for t in texts if not t.strip()) / max(1, len(texts))


#: ── 加载模型 ────────────────────────────────────────────
STRIP = ("module.", "_orig_mod.")


def strip(k):
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def build_model(ckpt, lora_path=None, device="cuda", dtype=torch.bfloat16):
    from research.pretrain500 import GPT500
    from ops.vlm.projector import inject_lora
    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    arch, vocab, sd = ck["arch"], ck["vocab"], ck["model"]
    sd = {strip(k): v for k, v in sd.items()}
    model = GPT500(vocab=vocab, modern=arch.get("modern", True), tie=True, **arch)
    model.load_state_dict(sd, strict=True)
    if lora_path and os.path.isfile(lora_path):
        inject_lora(model, r=16, alpha=32)
        st = torch.load(lora_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(st.get("lora", st), strict=False)
        print(f"  LoRA 载入：missing {len(missing)} · unexpected {len(unexpected)}")
    model.eval().to(device, dtype=dtype)
    return model, ck["vocab"]


def load_tok(path="/root/autodl-tmp/tokenizer65k/tokenizer.json"):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


#: ── 三项测量 ────────────────────────────────────────────
@torch.no_grad()
def text_val_loss(model, device, n_batches=32, batch=2, seq=512, seed=20261112):
    arr = np.asarray(np.memmap(VAL_BIN, dtype=np.uint16, mode="r")).astype(np.int64)
    rng = np.random.default_rng(seed)
    tot, ntok = 0.0, 0
    for _ in range(n_batches):
        need = batch * (seq + 1)
        st = int(rng.integers(0, max(1, len(arr) - need - 2)))
        chunk = arr[st:st + need].reshape(batch, seq + 1)
        x = torch.from_numpy(chunk[:, :-1]).to(device)
        y = torch.from_numpy(chunk[:, 1:]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        tot += float(loss) * y.numel()
        ntok += y.numel()
    return tot / max(1, ntok)


@torch.no_grad()
def generate(model, tok, prompt, max_new=64, device="cuda"):
    ids = tok.encode(prompt).ids
    logits, past = model(torch.tensor([ids], device=device), None, True)
    out = []
    for _ in range(max_new):
        t = int(torch.argmax(logits[0, -1]).item())
        if t == 1:
            break
        out.append(t)
        logits, past = model(torch.tensor([[t]], device=device), past, True)
    return tok.decode(out)


def measure(ckpt, lora, device):
    tok = load_tok()
    print("载入模型…", flush=True)
    model, vocab = build_model(ckpt, lora, device)
    print("  纯文本 val loss…", flush=True)
    vl = text_val_loss(model, device)
    print("  生成 10 条样本…", flush=True)
    texts = [generate(model, tok, p, device=device) for p in PROMPTS]
    return {
        "ckpt": ckpt,
        "lora": lora or "",
        "val_loss": round(vl, 4),
        "distinct3": round(distinct3(texts), 4),
        "rep_span_pct": round(rep_span_pct(texts), 2),
        "blank_pct": round(blank_pct(texts), 2),
        "samples": [t[:80] for t in texts[:3]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--mode", choices=["baseline", "candidate"], default="candidate")
    ap.add_argument("--baseline", default="/root/monitor/accept/baseline.json")
    ap.add_argument("--out", default="/root/monitor/accept/last.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-loss-up", type=float, default=3.0, help="val loss 允许涨幅 %")
    ap.add_argument("--max-d3-down", type=float, default=0.01)
    ap.add_argument("--max-rep-up", type=float, default=1.0)
    a = ap.parse_args()

    m = measure(a.ckpt, a.lora, a.device)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(m, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n测量结果：val_loss {m['val_loss']} · distinct3 {m['distinct3']} · "
          f"rep_span {m['rep_span_pct']}% · blank {m['blank_pct']}%")

    if a.mode == "baseline":
        os.makedirs(os.path.dirname(a.baseline), exist_ok=True)
        json.dump(m, open(a.baseline, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"已记录基线 → {a.baseline}")
        return 0

    if not os.path.isfile(a.baseline):
        print(f"❌ 找不到基线 {a.baseline}，先跑 --mode baseline")
        return 2
    b = json.load(open(a.baseline, encoding="utf-8"))
    fails = []
    dl = 100 * (m["val_loss"] - b["val_loss"]) / max(1e-9, b["val_loss"])
    if dl > a.max_loss_up:
        fails.append(f"val loss 涨 {dl:.1f}%（上限 {a.max_loss_up}%）")
    dd = m["distinct3"] - b["distinct3"]
    if dd < -a.max_d3_down:
        fails.append(f"distinct3 掉 {dd:+.4f}")
    dr = m["rep_span_pct"] - b["rep_span_pct"]
    if dr > a.max_rep_up:
        fails.append(f"rep_span 涨 {dr:+.2f}pp")

    print("\n对照基线：")
    print(f"  val loss  {b['val_loss']} → {m['val_loss']}  ({dl:+.1f}%)")
    print(f"  distinct3 {b['distinct3']} → {m['distinct3']}  ({dd:+.4f})")
    print(f"  rep_span  {b['rep_span_pct']}% → {m['rep_span_pct']}%  ({dr:+.2f}pp)")
    if fails:
        print("\n❌ 验收不通过：")
        for f in fails:
            print("   -", f)
        print("   → 建议回滚 LoRA（或降 loRA lr / 提高文本回放比例）")
        return 1
    print("\n✅ 验收通过：文字能力在容差内")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
