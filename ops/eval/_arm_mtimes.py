"""查 M500L / N336 这些臂的权重文件路径与修改时间（只读）。

目的：判断"历史回复复现不了"是不是因为**权重文件被重新导出过**。
"""
from __future__ import annotations

import pathlib
import re
import time

s = pathlib.Path(r"ops\chat\webchat.py").read_text(encoding="utf-8")
i = s.find("MODELS = {")
head = s[i:]
ends = head.find("\n}\n")
block = head[:ends if ends > 0 else 4000]

keys = ["M500L_S12", "M500L_S16", "M500L_S10", "M500L_S14", "N336S8", "N336S6", "a15", "xlSFv3"]
pat = re.compile(r'"([^"]+)":\s*\(([^\n]+)\)')
found = {}
for k, rest in pat.findall(block):
    found[k] = rest.strip()

print(f"{'arm':<14}{'路径':<70}{'mtime':<20}")
for k in keys:
    rest = found.get(k, "")
    m = re.search(r'[rR]"([^"]+)"', rest) or re.search(r'"([^"]+)"', rest)
    if not m:
        print(f"{k:<14}(没解析出路径)  {rest[:60]}")
        continue
    p = pathlib.Path(m.group(1))
    if p.exists():
        st = p.stat()
        print(f"{k:<14}{str(p)[:68]:<70}"
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime)):<20}"
              f"{st.st_size/1e6:>7.1f} MB")
    else:
        print(f"{k:<14}{str(p)[:68]:<70}(不存在)")
