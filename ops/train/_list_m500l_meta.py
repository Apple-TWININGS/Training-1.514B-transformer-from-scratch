#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""列出 M500L 各 checkpoint 的元信息：哪些做过 SFT、哪些是纯预训练。

用户 2026-10-31 说「我忘记是哪个了，反正有一个从来没做过 SFT，有一个训练到了 S16」。
这里用 mmap 只读 meta，不去真的装权重。
"""
from __future__ import annotations

import pathlib

import torch


def main() -> int:
    for p in sorted(pathlib.Path("checkpoints/m500l").glob("*.pt")):
        try:
            sd = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {p.name:<20} 读失败 {type(e).__name__}")
            continue
        meta = sd.get("meta") or {}
        pt = meta.get("posttrain")
        arch = meta.get("arch")
        size = p.stat().st_size / 1e9
        flag = "有SFT" if pt else "无SFT"
        print(f"  {p.name:<20}{size:5.2f} GB  架构={arch:<8}{flag:<6}{pt if pt else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
