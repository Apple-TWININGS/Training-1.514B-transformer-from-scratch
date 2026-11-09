# -*- coding: utf-8 -*-
"""体检 E:\\模型权重备份\\语料：每份是什么、多少条、什么格式、样本长什么样。"""
import json
import pathlib
from collections import Counter

SRC = pathlib.Path(r"E:\模型权重备份\语料")
OUT = pathlib.Path("D:/_work/hist_sft_probe.md")

files = sorted(SRC.glob("*.json"), key=lambda p: -p.stat().st_size)
out = ["# 历史 SFT 语料体检\n",
       "共 %d 个 json · %.1f MB\n" % (len(files),
                                     sum(p.stat().st_size for p in files) / 2**20)]

for p in files[:14]:
    mb = p.stat().st_size / 2**20
    out.append("\n## %s（%.1f MB）\n" % (p.name, mb))
    try:
        d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
    except Exception as e:
        out.append("- 解析失败：%s" % type(e).__name__)
        continue
    if isinstance(d, list):
        arr = d
        out.append("- 类型：list · **%d 条**" % len(arr))
    elif isinstance(d, dict):
        keys = list(d.keys())
        out.append("- 类型：dict · 顶层键 %s" % keys[:6])
        arr = None
        for k in ("data", "sft", "items", "rows", "conversations"):
            if isinstance(d.get(k), list):
                arr = d[k]
                out.append("- 数据在 `%s` · **%d 条**" % (k, len(arr)))
                break
    else:
        out.append("- 类型：%s" % type(d).__name__)
        continue
    if not arr:
        continue
    it = arr[0]
    if isinstance(it, dict):
        out.append("- 首条字段：%s" % sorted(it.keys())[:8])
        for k in ("q", "question", "prompt", "instruction", "input", "tag", "category"):
            if k in it:
                v = str(it[k]).replace("\n", " ")[:100]
                out.append("  - `%s`：%s" % (k, v))
        if "messages" in it:
            ms = it["messages"]
            out.append("  - messages %d 轮 · 首条 role=%s content=%s"
                       % (len(ms), ms[0].get("role") if ms else "?",
                          str(ms[0].get("content"))[:80] if ms else ""))
        tg = Counter(x.get("tag") or x.get("category") or "?" for x in arr[:3000]
                     if isinstance(x, dict))
        if tg:
            out.append("  - tag 分布（前 6）：%s" % dict(tg.most_common(6)))
    else:
        out.append("- 首条是 %s：%s" % (type(it).__name__, str(it)[:100]))

OUT.write_text("\n".join(out), encoding="utf-8")
print("写出", OUT)
