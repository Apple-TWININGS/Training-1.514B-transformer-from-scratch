"""为 019 生成下载清单：URL 编码的相对路径 + 已选页区间 + 应扫页数。

019 上的下载脚本按这个清单逐条 curl（本机 8100 端口的静态服务）。
"""
from __future__ import annotations

import json
import pathlib
from urllib.parse import quote

META = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_upload.json")
OUT = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_019_list.tsv")
SERVER = "http://172.31.114.50:8100/"

rows = json.loads(META.read_text(encoding="utf-8"))
lines = []
for r in rows:
    rel = r["rel"]
    url = SERVER + quote(rel)
    lines.append(f"{rel}\t{url}\t{r['sel_pages']}\t{r['pages']}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
tot = sum(r["bytes"] for r in rows)
pages = sum(r["sel_pages"] for r in rows)
print(f"{len(rows)} 本 · {tot/1e9:.2f} GB · {pages:,} 页")
print(f"写出 {OUT}")
print("样例：")
for ln in lines[:2]:
    print("  " + ln[:160])
