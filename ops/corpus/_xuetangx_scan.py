"""盘点学堂在线课程笔记语料：主题、字数、代码块/公式密度、语言。"""
from __future__ import annotations

import pathlib
import re

D = pathlib.Path(r"D:\Users\wangx37\Desktop\JL\xuetangx\docs")
if not D.exists():
    D = pathlib.Path(r"C:\Users\wangx37\Desktop\JL\xuetangx\docs")

files = sorted(D.glob("*.md"))
print(f"{len(files)} 个 md\n")
print(f"{'字数':>8s}{'代码块':>7s}{'公式':>6s}{'汉字%':>7s}  标题")
tot_chars = 0
tot_code = tot_tex = 0
rows = []
for p in files:
    t = p.read_text(encoding="utf-8", errors="ignore")
    chars = len(t)
    tot_chars += chars
    code = len(re.findall(r"```", t)) // 2
    tex = len(re.findall(r"\$[^$]{2,}\$|\$\$", t))
    han = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    hanp = han / max(chars, 1) * 100
    tot_code += code
    tot_tex += tex
    rows.append((chars, code, tex, hanp, p.stem))
    print(f"{chars:>8,}{code:>7d}{tex:>6d}{hanp:>6.1f}%  {p.stem[:52]}")

print(f"\n合计 {tot_chars:,} 字 · 代码块 {tot_code} 个 · 公式标记 {tot_tex} 个")
print(f"估算 token（按 1.6 字/token）：{tot_chars/1.6/1e6:.2f}M")
print(f"\n=== 主题分布（按标题关键词）===")
key = {"AI/LLM": r"AI|LLM|大模型|GPT|Agent|RAG|微调|推理",
       "系统/网络": r"Kernel|系统|网络|容器|集群|操作系统|Linux",
       "机器人/具身": r"Robot|机器人|具身|运动|控制|ROS|PID|灵巧手",
       "数据/评估": r"评估|指标|实验|数据|标注|评测",
       "工程/实践": r"工程|部署|运维|Coding|项目|架构|实践",
       "行业应用": r"合同|金融|医疗|法律|教育|审查"}
for name, pat in key.items():
    hits = [r for r in rows if re.search(pat, r[4], re.I)]
    print(f"  {name:12s} {len(hits):3d} 篇 · {sum(h[0] for h in hits):>8,} 字")
