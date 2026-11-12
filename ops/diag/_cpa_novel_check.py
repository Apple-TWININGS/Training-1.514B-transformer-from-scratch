# -*- coding: utf-8 -*-
"""① 查 CPA/内控/管理类到底在哪 ② 查小说重复结构（2026-11-12）"""
import collections
import io
import json
import re

SFT = "/root/autodl-tmp/sft/sft_pro_v5.json"
rows = json.load(io.open(SFT, encoding="utf-8"))["sft"]
print(f"{SFT.split('/')[-1]}: {len(rows):,} 条\n")

#: ① CPA / 内控 / 管理 / 人力 / 营销 的关键词命中
KW = {
    "CPA/注册会计师": r"(CPA|注册会计师|审计准则|会计科目|函证|审计意见)",
    "审计/内控": r"(审计|内审|内控|内部控制|COSO)",
    "管理/组织": r"(管理学|组织行为|管理幅度|彼得原理|科层|激励理论)",
    "人力资源": r"(人力资源|招聘|绩效|薪酬|社保|劳动关系)",
    "市场营销": r"(营销|4P|品牌|渠道|定价策略|客户画像)",
    "基金/股票/量化": r"(基金|股票|量化|回测|夏普|市盈率|ETF|债券收益率)",
    "公务员": r"(公务员|行测|申论|事业单位)",
    "MBA": r"(MBA|工商管理|案例分析)",
    "汉语言文学": r"(汉语言|古代汉语|现代汉语|文学史|修辞)",
    "传媒": r"(传媒|新闻|采访|传播学|公关)",
    "生物": r"(细胞|遗传|DNA|蛋白质|生态)",
    "化学": r"(化学键|反应|摩尔|有机物|催化)",
    "天文": r"(天文|恒星|星系|黑洞|光年)",
    "美术": r"(美术|绘画|色彩|构图|油画)",
    "408/计算机基础": r"(408|数据结构|操作系统|计算机组成原理|计算机网络)",
}
print("== 关键词命中（全域扫描） ==")
for name, pat in KW.items():
    rx = re.compile(pat, re.I)
    hit = sum(1 for r in rows if rx.search(str(r.get("prompt", "")) + str(r.get("answer", ""))[:400]))
    print(f"  {name:<16}{hit:>8,}")

#: ② 小说重复结构
novel = [r for r in rows if str(r.get("tag", "")) == "novel_persona"]
print(f"\n== novel_persona {len(novel):,} 条 ==")
exact = len({(str(r.get('prompt','')), str(r.get('answer',''))) for r in novel})
prompt_only = len({str(r.get('prompt', '')).strip() for r in novel})
prefix40 = len({str(r.get('prompt', '')).strip()[:40] for r in novel})
prefix20 = len({str(r.get('prompt', '')).strip()[:20] for r in novel})
print(f"  (prompt,answer) 唯一 {exact:,} · prompt 唯一 {prompt_only:,} · "
      f"前 40 字唯一 {prefix40:,} · 前 20 字唯一 {prefix20:,}")
dup_ex = collections.Counter(str(r.get('prompt', '')).strip() for r in novel)
top = dup_ex.most_common(5)
print("  高频 prompt 示例：")
for p, c in top:
    print(f"    ×{c}  {p[:60]}")
