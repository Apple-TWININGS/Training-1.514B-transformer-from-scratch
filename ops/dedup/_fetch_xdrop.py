"""把 002 上的 xdrop.json 取回并摘要（不走 PowerShell 内联引号）。"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

cmd = [sys.executable, r"D:\my_projects\_dsh_gpu\ssh_run.py", "--env",
       r"D:\my_projects\_dsh_gpu\gpu.env.b1b", "cat <HOME>/xdedup/xdrop.json"]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8-sig",
                   errors="replace", cwd=r"D:\my_projects\_dsh_gpu")
txt = (r.stdout or "").strip()
i, j = txt.find("{"), txt.rfind("}")
if i < 0:
    print("取回失败:", txt[:400], (r.stderr or "")[:300])
    raise SystemExit(1)
rep = json.loads(txt[i:j + 1])
out = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\xdrop_v20.json")
out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"总篇数   {rep['total_docs']:,}")
print(f"重复篇   {rep['dup_docs']:,}  ({rep['dup_pct']}%)")
print("\n跨 profile 重复最多的组合：")
for k, v in rep["cross_pairs_top"][:10]:
    print(f"   {k:48s} {v:>10,} 篇")
print("\n按 profile 的删除量（前 12）：")
for k, v in list(rep["per_profile_drop"].items())[:12]:
    print(f"   {k:24s} {v:>10,} 篇")
print(f"\n写出 {out}")
