# -*- coding: utf-8 -*-
"""给 _sft_from_ckpt_051.py 补 rope_theta：从 ckpt meta 读 theta 建模型，并存回 meta。

背景（2026-11-28 06:00）：8K CPT 的 ckpt 用 theta=500k 训练，但 SFT 训练器建模型时没有把
meta.rope_theta 传进 GPT500，退回了默认 10000 → 位置编码与权重不匹配，SFT 输出质量崩
（8K-SFT v1 语义 252，safety 13）。这里把 theta 读进来并写回新 ckpt 的 meta，评测器才能对。
"""
from __future__ import annotations

import pathlib

P = pathlib.Path("<HOME>/repo/ops/train/_sft_from_ckpt_051.py")

OLD = '    log(f"架构（从权重反推）: {cfg}")\n    model = GPT500('
NEW = ('    theta = float(meta.get("rope_theta") or 10000.0)\n'
       '    cfg["rope_theta"] = theta\n'
       '    log(f"架构（从权重反推）: {cfg} · rope_theta={theta:.0f}")\n'
       '    model = GPT500(')

OLD2 = "        modern=str(cfg.get(\"arch\")) == \"modern\",\n        tie=bool(cfg.get(\"tie\", False)),\n    )"
NEW2 = ("        modern=str(cfg.get(\"arch\")) == \"modern\",\n"
        "        tie=bool(cfg.get(\"tie\", False)),\n"
        "        rope_theta=theta,\n"
        "    )")

OLD3 = '"meta": {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg,'
NEW3 = ('"meta": {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg,\n'
        '                                 "rope_theta": float(cfg.get("rope_theta") or 10000.0),')

OLD4 = 'meta = {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg, "tokenizer": "tok65k",'
NEW4 = ('meta = {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg,\n'
        '            "rope_theta": float(cfg.get("rope_theta") or 10000.0), "tokenizer": "tok65k",')


def main() -> int:
    t = P.read_text(encoding="utf-8")
    if "rope_theta=theta" in t:
        print("already patched")
        return 0
    for old, new in ((OLD, NEW), (OLD2, NEW2), (OLD3, NEW3), (OLD4, NEW4)):
        if old not in t:
            print("anchor missing:", old[:60])
            return 1
        t = t.replace(old, new, 1)
    P.write_text(t, encoding="utf-8")
    print("trainer rope_theta patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
