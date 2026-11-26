# -*- coding: utf-8 -*-
"""LoRA 视觉阶段的文本能力 acceptance gate（2026-11-26）。

规则（另一位陈深的意见）：LoRA 训练可能顺带把文本能力搞退化；
训完/训中在**固定文本 val 切片**上测两张卷：
  · 基线：不注入 LoRA 的主干（纯文本路径）；
  · 对照：注入 LoRA 后的主干（视觉模式）；
两者相对差 > 3% 就判定退化，回滚（不要这个 LoRA 权重）。

用法：
  python ops/vlm/_text_gate.py --ckpt /root/autodl-tmp/ckpt_100p/base100p.pt \
      --lora /root/autodl-tmp/vlm_data/lora_scene_1126.pt --tokens 500000
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500               # noqa: E402
from ops.vlm.projector import LoRALinear              # noqa: E402

STRIP = ("module.", "_orig_mod.")
VAL_BIN = "/root/autodl-tmp/corpus-v21/guten_books/*.bin"


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k


def load_model(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = {strip(k): v for k, v in ck["model"].items()}
    arch = ck["arch"]
    m = GPT500(vocab=ck["vocab"], modern=arch.get("modern", True), tie=True, **arch)
    m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    return m.eval().cuda(), arch


def load_val(tokens: int = 500_000, seq: int = 2048) -> torch.Tensor:
    import glob
    files = sorted(glob.glob(VAL_BIN))
    arrs, tot = [], 0
    for f in reversed(files):
        a = np.fromfile(f, dtype=np.uint16)
        if a.size:
            arrs.append(a); tot += a.size
        if tot >= tokens:
            break
    data = np.concatenate(list(reversed(arrs)))[-tokens:]
    n = data.size // seq
    return torch.from_numpy(data[: n * seq].astype(np.int64)).cuda()


@torch.no_grad()
def ce(model, data: torch.Tensor, seq: int = 2048) -> float:
    tot, n = 0.0, 0
    for i in range((data.numel() - 1) // seq):
        x = data[i * seq:(i + 1) * seq].unsqueeze(0)
        y = data[i * seq + 1:(i + 1) * seq + 1]
        if y.numel() != seq:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        tot += float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1)))
        n += 1
    return tot / max(1, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_100p/base100p.pt")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--tokens", type=int, default=500_000)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--out", default="/root/autodl-tmp/eval/text_gate.json")
    a = ap.parse_args()
    model, arch = load_model(a.ckpt)
    val = load_val(a.tokens)
    base = ce(model, val)
    import torch.nn as nn
    lk = torch.load(a.lora, map_location="cpu", weights_only=False)
    state = lk["lora"] if isinstance(lk, dict) and "lora" in lk else lk
    # 注入 attn/mlp 的 LoRA 占位，再加载权重
    n_lora = 0
    for b in model.blocks:
        for sub_attr, names in (("attn", ("wq", "wk", "wv", "wo")), ("mlp", ("w1", "w2", "w3"))):
            sub = getattr(b, sub_attr)
            for nm in names:
                lin = getattr(sub, nm)
                if isinstance(lin, nn.Linear):
                    setattr(sub, nm, LoRALinear(lin, r=8, alpha=16.0)); n_lora += 1
    model = model.to(device="cuda")
    miss = model.load_state_dict(state, strict=False)
    print(f"LoRA 注入 {n_lora} 层 · missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}", flush=True)
    with_lora = ce(model, val)
    rel = (with_lora - base) / base
    ok = rel <= a.tol
    rec = {"ckpt": a.ckpt, "lora": a.lora, "lora_tensors": n_lora,
           "text_ce_base": round(base, 5), "text_ce_lora": round(with_lora, 5),
           "rel_delta": round(rel, 4), "tol": a.tol, "pass": bool(ok)}
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    p = pathlib.Path(a.out)
    hist = []
    if p.exists():
        try:
            hist = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            hist = []
    hist.append(rec)
    p.write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    print("GATE PASS" if ok else "GATE FAIL（回滚这个 LoRA）")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
