"""在 `小模型语料` 的故事文档里找关键词，判断模型是在「消化语料」还是在「顺应 prompt」。

docx 是 zip，直接解 word/document.xml 抽文本即可（不依赖 python-docx）。
"""
from __future__ import annotations

import pathlib
import re
import zipfile

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料")
KEYS = ["李晓", "老姚", "毛肚", "麻辣香锅", "拉尼亚凯亚", "烛龙", "0.0258",
        "桌宠", "pythonw", "煎饼果子", "万卡", "逆子", "松果体", "食堂"]


def text_of(p: pathlib.Path) -> str:
    try:
        if p.suffix.lower() == ".docx":
            with zipfile.ZipFile(p) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            return re.sub(r"<[^>]+>", "", xml)
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:  # noqa: BLE001
        return ""


docs = [p for p in ROOT.glob("*")
        if p.is_file() and p.suffix.lower() in (".docx", ".doc", ".txt", ".md")]
print(f"扫 {len(docs)} 个文档")
blob = {}
for p in docs:
    t = text_of(p)
    if t:
        blob[p.name] = t
tot_chars = sum(len(v) for v in blob.values())
print(f"可读 {len(blob)} 个 · 合计 {tot_chars:,} 字\n")

print(f"{'关键词':10s} 命中文档")
for k in KEYS:
    hits = [n for n, t in blob.items() if k in t]
    flag = "✅" if hits else "—"
    print(f"  {flag} {k:10s} {len(hits):2d} 个：{', '.join(h[:22] for h in hits[:3])}")
