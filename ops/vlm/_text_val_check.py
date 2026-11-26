# -*- coding: utf-8 -*-
"""视觉对齐前后「文本 val」对照检查（2026-11-26，另一个陈深的建议）。

背景：投影层训练只更新 projector、主干冻结，理论上文本能力不应变化；但实际会因
dtype 转换 / 加载路径 / 评测代码差异掉 0.01–0.03。这个脚本用**同一份文本 val 切片**
在「对齐前（纯主干）」和「对齐后（主干+已训 projector 但文本路径不变）」各测一次
交叉熵，差值超过 0.03 就报警。

用法（051，投影层训练前后各跑一次）：
  python ops/vlm/_text_val_check.py --ckpt /root/base100p.pt --tag before
  python ops/vlm/_text_val_check.py --ckpt /root/base100p.pt --tag after \
      --json /root/autodl-tmp/vlm_data/projector_align100_1126.pt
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
from research.pretrain500 import GPT500  # noqa: E402

VAL_BINS = ["/root/autodl-tmp/corpus-v23/books_zh2_eos/val.bin",
            "/root/autodl-tmp/corpus-v23/ultrafine_clean_eos/val.bin",
            "/root/autodl-tmp/corpus-v21/books_zh/*.bin"]
STRIP = ("module.", "_orig_mod.")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k


def load_model(path: str, seq: int = 2048):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = {strip(k): v for k, v in ck["model"].items()}
    arch = ck["arch"]
    m = GPT500(vocab=ck["vocab"], modern=arch.get("modern", True), tie=True, **arch)
    m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    m.eval().cuda()
    return m


def load_val(seq: int = 2048, n_windows: int = 16) -> torch.Tensor:
    import glob as _glob
    for b in VAL_BINS:
        ps = [pathlib.Path(x) for x in _glob.glob(b)] if "*" in b else ([pathlib.Path(b)] if pathlib.Path(b).exists() else [])
        for p in ps:
            a = np.fromfile(str(p), dtype=np.uint16).astype(np.int64)
            need = seq * n_windows + 1
            if a.size >= need:
                return torch.from_numpy(a[:need]).cuda()
    raise SystemExit("找不到文本 val 切片")


@torch.no_grad()
def text_loss(model, val: torch.Tensor, seq: int = 2048, bs: int = 4) -> float:
    tot, n = 0.0, 0
    per = seq * bs
    for i in range(0, val.numel() - seq - 1, per):
        x = val[i:i + per].view(-1, seq)
        y = val[i + 1:i + 1 + per].view(-1, seq)
        if x.shape != y.shape:
            break
        logits = model(x)
        tot += float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1)))
        n += 1
    return tot / max(1, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--out", default="/root/autodl-tmp/eval/text_val_check.json")
    a = ap.parse_args()
    model = load_model(a.ckpt)
    val = load_val()
    loss = text_loss(model, val)
    rec = {"tag": a.tag, "ckpt": a.ckpt, "projector": a.json, "text_val_ce": round(loss, 5),
           "val_tokens": int(val.numel())}
    p = pathlib.Path(a.out)
    hist = []
    if p.exists():
        try:
            hist = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            hist = []
    hist.append(rec)
    p.write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    # 对齐前/后差值检查
    tags = {r["tag"]: r["text_val_ce"] for r in hist}
    if "before" in tags and "after" in tags:
        d = tags["after"] - tags["before"]
        print(f"Δ(after-before) = {d:+.5f}  {'⚠️ 超过 0.03，检查投影层是否改到主干' if abs(d) > 0.03 else '✅ 在容差内'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
