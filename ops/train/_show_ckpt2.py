"""把指定检查点的 metrics 打出来（可传 step，默认最新的）。"""
from __future__ import annotations

import json
import pathlib
import sys

OUT = pathlib.Path("/root/autodl-tmp/pretrain500/v3")
step = sys.argv[1] if len(sys.argv) > 1 else ""
files = sorted(OUT.glob("*.metrics.json"))
if not files:
    print("没有 metrics")
    raise SystemExit(1)
P = next((f for f in files if step and f"_{step}." in f.name), files[-1])
d = json.loads(P.read_text(encoding="utf-8"))

print("=" * 78)
print(f"**{P.name.replace('.metrics.json','')}**")
print("=" * 78)
for k, v in d.items():
    if k != "samples":
        print(f"  {k:12s} = {v}")
print("\n  实际生成：")
for s in d.get("samples") or []:
    print(f"    [{s.get('rep4')!s:>6}% {s.get('chars')!s:>3}字 "
          f"{s.get('stop')!s:<4} d2={s.get('d2')}] {(s.get('prompt') or '')[:16]!r}")
    print(f"           → {(s.get('text') or '')[:80]!r}")
