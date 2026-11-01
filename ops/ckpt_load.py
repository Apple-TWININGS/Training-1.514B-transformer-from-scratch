# -*- coding: utf-8 -*-
"""统一的 checkpoint 加载：**预训练底座（没有 meta）也能读**。

踩过的坑：
    · `M500L.latest.pt` 顶层只有 `{model, head, step, done}`，没有 `meta` / `config`
      ⇒ `_bench_pt_run.load_ckpt` 会 `KeyError: 'config'`；
    · 底座和 SFT 同架构（`M500L` 一直是 legacy：d1280/26 层/16 头/4KV/hidden3456/不 tie）
      ⇒ 缺 meta 时**借用同目录 SFT 权重的 arch_cfg** 就行，不用猜。
"""
from __future__ import annotations

import pathlib

import torch

DEFAULT_REF = "M500L_S.pt"


def load_any(path: str | pathlib.Path, ref_name: str = DEFAULT_REF, device: str = "cpu"):
    """返回 `(model, bundle, eos_id)`；`ref_name` 只用于给"无 meta 的底座"补 arch_cfg。"""
    from research import tok65k
    from research.pretrain500 import GPT500

    path = pathlib.Path(path)
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    meta = ck.get("meta") or {}
    if not meta:
        ref = path.parent / ref_name
        if not ref.is_file():
            raise SystemExit(f"{path.name} 没有 meta，且找不到参考权重 {ref}")
        rmeta = torch.load(str(ref), map_location="cpu", weights_only=False)["meta"]
        meta = {"arch": rmeta.get("arch", "legacy"), "arch_cfg": rmeta["arch_cfg"],
                "posttrain": rmeta.get("posttrain") or {}}
    ac = meta["arch_cfg"]
    wpe = (ck.get("model") or {}).get("wpe.weight")
    max_pos = int(wpe.shape[0]) if wpe is not None else 4096
    model = GPT500(vocab=ac["vocab"], d=ac["d"], n_layer=ac["layers"], n_head=ac["heads"],
                   n_kv=ac["kv_heads"], hidden=ac["hidden"], max_seq=max_pos,
                   modern=ac.get("arch") != "legacy", tie=ac["tie"])
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    eos = int((meta.get("posttrain") or {}).get("eos_id") or 1)
    bundle = tok65k.load(eos_id=eos)
    return model, bundle, eos
