"""把 V3 第一个检查点的 metrics 打成人能读的格式。"""
from __future__ import annotations

import json
import pathlib
import sys

P = pathlib.Path("/root/autodl-tmp/pretrain500/v3/M500L_V3_s61036.pt.metrics.json")
d = json.loads(P.read_text(encoding="utf-8"))

print("=" * 78)
print("**V3 第一个检查点 · 1B token（step 61,036）**")
print("=" * 78)
for k, v in d.items():
    if k != "samples":
        print(f"  {k:12s} = {v}")

print("\n  5 条实际生成：")
for s in d.get("samples") or []:
    r = s.get("rep4")
    ch = s.get("chars")
    st = s.get("stop")
    pr = (s.get("prompt") or "")[:16]
    tx = (s.get("text") or "")[:64]
    print(f"    [{r:>5}% {ch:>3}字 {st:<4}] {pr!r}")
    print(f"           → {tx!r}")

#: 判据（从零训 1B 阶段：rep4 不设限，只看 loss/eos/d2）
print("\n" + "=" * 78)
print("阶段判据（1B = 10%）")
print("=" * 78)
print("  rep4：**不设限**（训练早期必然高，冒烟阶段 150M 时就已 100%）")
print("  eos ：能出现 >0 就说明开始学「停」")
print("  d2  ：只要能出现 >0.1 的值就说明不是全程塌缩")
print("  真正判成功/失败看 **3B 之后**的 rep4 是否开始下降")
