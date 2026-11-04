"""挑一批还没 OCR 的书，供 019 并行处理。

策略
----
· 从 `_ocr_worklist.csv` 里取 **B 档**（浅尝 25%，页数少、体积小）
· 排除本机 / worker 已经产出的 txt
· 按 PDF 体积从小到大挑，控制总量 ≤ 7 GB（019 只剩 34GB，还要留 OCR 产物和缓冲）
"""
from __future__ import annotations

import csv
import json
import pathlib

WL = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_ocr_worklist.csv")
DONE_LOCAL = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_txt_ocr")
ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUT = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_upload.txt")
BUDGET = 7 << 30

done = {p.stem for p in DONE_LOCAL.glob("*.txt")} if DONE_LOCAL.is_dir() else set()
rows = list(csv.DictReader(open(WL, encoding="utf-8-sig", errors="replace")))

cand = []
missing = 0
for r in rows:
    if r.get("tier") != "B":
        continue
    name = pathlib.Path(r["path"]).stem
    if name in done:
        continue
    #: CSV 里是旧的 E: 路径，按 `_语料_20261027\` 之后的部分重映射
    rel = str(r["path"]).split("_语料_20261027\\")[-1].replace("\\", "/")
    p = ROOT / rel
    if not p.is_file():
        #: 文件名可能被截断，按 stem 找
        hits = list(ROOT.rglob(name + ".pdf"))
        if not hits:
            missing += 1
            continue
        p = hits[0]
    cand.append((p.stat().st_size, rel, name, int(r["sel_pages"]), int(r["pages"])))

cand.sort()
sel, tot, pages = [], 0, 0
for size, rel, name, selp, allp in cand:
    if tot + size > BUDGET:
        continue
    sel.append((rel, size, selp, allp))
    tot += size
    pages += selp

print(f"候选 {len(cand)} 本 · 缺文件 {missing}")
print(f"入选 {len(sel)} 本 · {tot/1e9:.2f} GB · 待扫 {pages:,} 页")
print(f"按 12 进程 × 2.5s/页 → 约 {pages*2.5/12/3600:.1f} 小时")
OUT.write_text("\n".join(r for r, *_ in sel) + "\n", encoding="utf-8")
print(f"清单写出 {OUT}")
#: 同时存一份带元信息的
meta = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_upload.json")
meta.write_text(json.dumps([{"rel": r, "bytes": s, "sel_pages": sp, "pages": ap}
                            for r, s, sp, ap in sel], ensure_ascii=False, indent=1),
                encoding="utf-8")
print(f"元信息写出 {meta}")
