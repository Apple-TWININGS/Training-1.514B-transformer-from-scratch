"""打指定 step 的检查点 metrics（按 `s<step>.` 匹配）。"""
from __future__ import annotations

import json
import pathlib
import sys

OUT = pathlib.Path("/root/autodl-tmp/pretrain500/v3")
step = sys.argv[1] if len(sys.argv) > 1 else ""
P = OUT / f"M500L_V3_s{step}.pt.metrics.json"
if not P.is_file():
    print("找不到", P)
    raise SystemExit(1)
d = json.loads(P.read_text(encoding="utf-8"))

print("=" * 78)
print(f"**{P.stem.replace('.pt', '')}**")
print("=" * 78)
for k, v in d.items():
    if k != "samples":
        print(f"  {k:12s} = {v}")
print("\n  实际生成：")
for s in d.get("samples") or []:
    print(f"    [{s.get('rep4')!s:>6}% {s.get('chars')!s:>3}字 "
          f"{s.get('stop')!s:<4} d2={s.get('d2')}] "
          f"{(s.get('prompt') or '')[:16]!r}")
    print(f"           → {(s.get('text') or '')[:80]!r}")
