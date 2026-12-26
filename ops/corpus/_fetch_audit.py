"""把 002 上的 audit_v20.json 取回并生成精简表。"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

SSH = [sys.executable, r"D:\my_projects\_dsh_gpu\ssh_run.py", "--env",
       r"D:\my_projects\_dsh_gpu\gpu.env.worker"]
PY = ["<HOME>/miniconda3/bin/python"]

#: 用 002（b1b）取回
cmd = [sys.executable, r"D:\my_projects\_dsh_gpu\ssh_run.py", "--env",
       r"D:\my_projects\_dsh_gpu\gpu.env.b1b", "cat <HOME>/audit_v20.json"]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8-sig",
                   errors="replace", cwd=r"D:\my_projects\_dsh_gpu")
txt = (r.stdout or "").strip()
i, j = txt.find("{"), txt.rfind("}")
if i < 0 or j <= i:
    print("取回失败：", txt[:300], (r.stderr or "")[:300])
    raise SystemExit(1)
rep = json.loads(txt[i:j + 1])
out = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\audit_v20.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

P = rep["profiles"]
print(f"v20 · {rep['total_tokens']:,} token · 样本 {rep['sampled_tokens']:,} · "
      f"跨 profile 8-gram 唯一率 {rep['cross_prof_uniq8']}")
print(f"\n{'profile':22s}{'B tok':>8s}{'汉字%':>7s}{'英文%':>7s}{'数字%':>7s}"
      f"{'唯一8g':>8s}{'ctrl‰':>7s}{'乱码‰':>7s}{'html‰':>7s}")
for k in sorted(P, key=lambda x: -P[x]["tokens_manifest"])[:26]:
    s = P[k]
    print(f"{k[:22]:22s}{s['tokens_manifest']/1e9:8.2f}{s['han_pct']:7.1f}"
          f"{s['ascii_alpha_pct']:7.1f}{s['digit_pct']:7.1f}{s['uniq8_ratio']:8.3f}"
          f"{s['ctrl_per_1k']:7.2f}{s['ufffd_per_1k']:7.2f}{s['html_per_1k']:7.2f}")
print(f"\n写出 {out}")
