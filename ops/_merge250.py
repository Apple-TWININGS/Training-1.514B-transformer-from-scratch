# -*- coding: utf-8 -*-
"""把多条 250M 臂合并成一条（uniform / task-arithmetic / TIES），并先算"合并可行性"诊断。

为什么值得试：20 条 `sft250m-r*` 的 **config 完全相同**（18 层 / d=1024 / 16 头 / 词表 32000 char）、
**同一个 `run_id 5bb19dbc4c31875e` 根**、参数形状逐位一致 ⇒ 满足合并的前提。

但"前提满足"不等于"合了会更强"。线性模式连接（LMC）只在**同一损失盆地**里成立；
如果各臂训得很开，直接平均会把彼此的贡献抵消掉。所以本脚本先做两件事之一：

    --diagnose   算各臂 delta（θᵢ − θ₀）之间的**两两余弦相似度**：
                   接近 1   ⇒ 改的是同一个方向，平均 ≈ 放大，值得合
                   接近 0   ⇒ 各自改各自的（正交），平均会互相抵消
                   明显为负 ⇒ 对着干，平均必然更差
    --merge      三种合法规：
                   uniform   θ₀ + mean(θᵢ − θ₀)                 （等权，基线）
                   task      θ₀ + λ · mean(θᵢ − θ₀)              （λ 缩放抵消"平均变小"）
                   ties      每张量保留 |delta| 最大的 density 比例、按符号多数表决后平均
                             （Yadav et al., TIES-Merging —— 跨任务合并的常用解法）

用法：
    # 1) 先看能不能合
    python ops/_merge250.py --diagnose --base D:\\my_projects\\_merge250\\base\\5bb19dbc4c31875e.pt \\
        --arms D:\\my_projects\\_sft250m\\sft250m-r22L.pt,D:\\...\\sft250m-r24b.pt,...
    # 2) 合出来
    python ops/_merge250.py --merge --method ties --density 0.2 \\
        --base ... --arms ... --out D:\\my_projects\\_merge250\\M250-ties.pt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch


def load_state(path: str) -> tuple[dict, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.float() for k, v in ck["model"].items()}
    return sd, ck


def check_same(base: dict, arms: list[dict], names: list[str]) -> None:
    bkeys = set(base)
    for sd, nm in zip(arms, names):
        if set(sd) != bkeys:
            raise SystemExit(f"✗ {nm} 的参数名与父权重不一致（{len(set(sd) ^ bkeys)} 个不同）")
        for k in base:
            if base[k].shape != sd[k].shape:
                raise SystemExit(f"✗ {nm} 的 {k} 形状 {tuple(sd[k].shape)} != 父权重 {tuple(base[k].shape)}")


@torch.no_grad()
def diagnose(base: dict, arms: list[dict], names: list[str], keys: list[str]) -> None:
    """两两余弦相似度 + 每个臂相对父权重的 delta 范数。

    ⚠️ **流式累加**，不把整条 delta 向量物化：336M × 5 条臂拼起来要 7+ GB 内存
    （第一版就是那么写的，在 336M 上会直接吃爆），这里只维护点积与范数。
    """
    n = len(names)
    dot = [[0.0] * n for _ in range(n)]
    nrm = [0.0] * n
    print(f"在 {len(keys)} 个张量上算 delta 余弦（逐层除以其父权重范数，避免大张量一家独大）")
    for k in keys:
        scale = float(base[k].float().norm()) + 1e-8
        d = [(sd[k] - base[k]).reshape(-1) / scale for sd in arms]
        for i in range(n):
            nrm[i] += float((d[i] * d[i]).sum())
            for j in range(i, n):
                dot[i][j] += float((d[i] * d[j]).sum())
    for i in range(n):
        nrm[i] = nrm[i] ** 0.5
        print(f"  {names[i]:16s} |delta| = {nrm[i]:.4f}")

    print("\n两两余弦：")
    print("            " + "".join(f"{x[:10]:>12s}" for x in names))
    for i, a in enumerate(names):
        row = f"{a[:12]:12s}"
        for j, b in enumerate(names):
            if j < i:
                row += " " * 12
                continue
            cos = dot[i][j] / max(1e-12, nrm[i] * nrm[j])
            row += f"{cos:12.3f}"
        print(row)
    print("\n读法：>0.5 同一个方向（合并≈放大）｜0±0.2 正交（平均会抵消）｜<−0.2 对着干（必然更差）")


@torch.no_grad()
def merge(base: dict, arms: list[dict], method: str, lam: float, density: float) -> dict:
    out = {}
    for k, b in base.items():
        deltas = torch.stack([sd[k] - b for sd in arms])            # (N, ...)
        if method == "uniform":
            out[k] = b + deltas.mean(dim=0)
        elif method == "task":
            out[k] = b + lam * deltas.mean(dim=0)
        elif method == "ties":
            flat = deltas.reshape(len(arms), -1)
            keep = max(1, int(flat.shape[1] * density))
            trimmed = torch.zeros_like(flat)
            for i in range(len(arms)):
                idx = flat[i].abs().topk(keep).indices
                trimmed[i, idx] = flat[i, idx]
            #: 符号表决：按（保留后的）delta 之和定方向，只平均与它同号的
            sign = torch.sign(trimmed.sum(dim=0))
            agree = (torch.sign(trimmed) == sign.unsqueeze(0)) & (trimmed != 0)
            num = (trimmed * agree).sum(dim=0)
            den = agree.sum(dim=0).clamp(min=1)
            out[k] = b + (num / den).reshape(b.shape)
        else:
            raise SystemExit(f"不认识的方法 {method}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arms", required=True, help="逗号分隔的 .pt")
    ap.add_argument("--method", default="task", choices=["uniform", "task", "ties"])
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--density", type=float, default=0.2)
    ap.add_argument("--out", default="")
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--merge", action="store_true", help="合出权重（不给 --diagnose 时的默认行为）")
    ap.add_argument("--max-tensors", type=int, default=0, help="诊断时只取前 N 个张量（0=全用）")
    a = ap.parse_args()

    arm_paths = [p for p in a.arms.split(",") if p.strip()]
    names = [pathlib.Path(p).stem for p in arm_paths]
    base, base_ck = load_state(a.base)
    print(f"父权重 {pathlib.Path(a.base).name} · {len(base)} 张量")
    arms = []
    for p, nm in zip(arm_paths, names):
        sd, _ = load_state(p)
        print(f"  读入 {nm}")
        arms.append(sd)
    check_same(base, arms, names)
    print(f"✓ 形状全部一致（{len(arms)} 条臂）\n")

    if a.diagnose:
        keys = list(base)[: a.max_tensors] if a.max_tensors else list(base)
        diagnose(base, arms, names, keys)
        return 0

    if not a.out:
        raise SystemExit("--merge 需要 --out")
    merged = merge(base, arms, a.method, a.lam, a.density)
    meta = dict(base_ck.get("meta") or {})
    meta.update({"merged_from": names, "merge_method": a.method, "merge_lambda": a.lam,
                 "merge_density": a.density, "merge_base": pathlib.Path(a.base).stem})
    ck = {"model": {k: v for k, v in merged.items()}, "config": base_ck.get("config"), "meta": meta}
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    print(f"\n✓ 合并完成（{a.method}）→ {out} · {out.stat().st_size/1e6:.0f} MB")
    print(f"  记录在 meta：merged_from={names} method={a.method} λ={a.lam} density={a.density}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
