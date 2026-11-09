#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""1.5B 检查点加载器（SFT 阶段专用）：剥掉 DDP / torch.compile 的键名前缀。

为什么需要（2026-11-08 手动存档时发现）：
  预训练存档里的键名长这样：
      module._orig_mod.tok_emb.weight
      module._orig_mod.layers.0.attn.wqkv.weight
  即 `module.`（DDP 包装）+ `_orig_mod.`（torch.compile 包装）。
  预训练续训能直接 `load_state_dict` 是因为**两边同样被包装**；
  但 SFT 是单卡、不编译，键名对不上 ⇒ 直接加载会满屏 missing/unexpected。

另外注意：`tie=True` 时 `tok_emb.weight` 与 `head.weight` **共享同一块 storage**，
state_dict 里会出现两个键（都指向同一份数据），这不是错误，不要去重、不要报错。

用法：
  from _load_1b_ckpt import load_1b_into
  meta = load_1b_into(model, "/root/autodl-tmp/ckpt_31b_v2/ckpt_stable_step200200.pt")

自检（不真正加载权重，只用 meta 设备比键名）：
  python ops/sft/_load_1b_ckpt.py --ckpt <path>
"""
from __future__ import annotations

import argparse
import sys

import torch

#: 由外层到内层排列；逐个剥，直到不再变化
PREFIXES = ("module._orig_mod.", "module.", "_orig_mod.", "model.")


def strip_prefixed_keys(sd: dict) -> tuple[dict, int]:
    """剥掉所有已知前缀；返回 (新 dict, 剥过的键数)。"""
    n = 0
    out = {}
    for k, v in sd.items():
        kk = k
        changed = False
        while True:
            for p in PREFIXES:
                if kk.startswith(p):
                    kk = kk[len(p):]
                    changed = True
                    break
            else:
                break
        if changed:
            n += 1
        out[kk] = v
    return out, n


def load_1b(ckpt: str, map_location="cpu"):
    """读存档 → 返回 (arch, vocab, step, tokens_seen, 已剥前缀的 state_dict)。"""
    blob = torch.load(ckpt, map_location=map_location, weights_only=False)
    sd, n = strip_prefixed_keys(blob["model"])
    return blob.get("arch"), blob.get("vocab"), blob.get("step"), \
        blob.get("tokens_seen"), sd, n


def load_1b_into(model: torch.nn.Module, ckpt: str, strict: bool = True,
                 verbose: bool = True) -> dict:
    """把存档灌进一个**未包装**的模型；返回统计信息。

    失败时打印样例，而不是只抛一句 size mismatch。
    """
    arch, vocab, step, seen, sd, n = load_1b(ckpt)
    if verbose:
        print(f"存档：step={step} tokens_seen={seen} arch={arch} vocab={vocab}")
        print(f"剥掉前缀的键：{n}/{len(sd)}")

    tgt = model.state_dict()
    missing = [k for k in tgt if k not in sd]
    unexpected = [k for k in sd if k not in tgt]
    shape_bad = []
    for k in tgt:
        if k in sd and tuple(tgt[k].shape) != tuple(sd[k].shape):
            shape_bad.append((k, tuple(tgt[k].shape), tuple(sd[k].shape)))

    if verbose:
        print(f"目标模型键 {len(tgt)} · 存档键 {len(sd)}")
        print(f"缺失 {len(missing)} · 多余 {len(unexpected)} · 形状不符 {len(shape_bad)}")
        for k in missing[:5]:
            print("   缺失:", k, tuple(tgt[k].shape))
        for k in unexpected[:5]:
            print("   多余:", k, tuple(sd[k].shape))
        for k, a, b in shape_bad[:5]:
            print(f"   形状: {k} 模型{a} vs 存档{b}")

    if strict and (missing or unexpected or shape_bad):
        raise RuntimeError(
            "加载失败：缺失 %d / 多余 %d / 形状不符 %d（见上）。"
            "若 missing 里只有 head.weight，那是 tie 的正常现象，用 strict=False。"
            % (len(missing), len(unexpected), len(shape_bad)))

    model.load_state_dict(sd, strict=False)
    return {"step": step, "tokens_seen": seen, "arch": arch, "vocab": vocab,
            "missing": missing, "unexpected": unexpected, "shape_bad": shape_bad}


def _selfcheck(ckpt: str) -> int:
    """只用 meta 设备比对键名，不占内存。"""
    sys.path.insert(0, ".")
    from research.pretrain500 import GPT500

    arch, vocab, step, seen, sd, n = load_1b(ckpt, map_location="meta")
    print("存档 arch:", arch, "· vocab:", vocab, "· step:", step)
    print("剥前缀:", n, "个")
    model = GPT500(vocab=vocab, modern=True, tie=True, **arch)
    #: 用 meta 设备建一份，只为拿键名
    with torch.device("meta"):
        ref = GPT500(vocab=vocab, modern=True, tie=True, **arch)
    tgt = ref.state_dict()
    missing = [k for k in tgt if k not in sd]
    unexpected = [k for k in sd if k not in tgt]
    shape_bad = [(k, tuple(tgt[k].shape), tuple(sd[k].shape))
                 for k in tgt if k in sd and tuple(tgt[k].shape) != tuple(sd[k].shape)]
    print(f"\n期望键 {len(tgt)} · 存档键 {len(sd)}")
    print(f"缺失 {len(missing)} · 多余 {len(unexpected)} · 形状不符 {len(shape_bad)}")
    for k in missing[:6]:
        print("   缺失:", k)
    for k in unexpected[:6]:
        print("   多余:", k)
    for a in shape_bad[:6]:
        print("   形状:", a)
    ok = not missing and not unexpected and not shape_bad
    print("\n结论:", "✅ 键名与形状完全对齐，SFT 可直接 load_state_dict(strict=False)"
          if ok else "❌ 还有不对齐，见上")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_31b_v2/ckpt_stable_step200200.pt")
    a = ap.parse_args()
    raise SystemExit(_selfcheck(a.ckpt))
