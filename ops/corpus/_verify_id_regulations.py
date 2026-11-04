"""把 DeepSeek 给的印尼法规条目，和中台 regulation 库（34 条）交叉核对。

规则：编号能在本地库里找到 → 可信；找不到 → 标 unverified，不用于事实断言。
"""
from __future__ import annotations

import json
import re
import urllib.request

API = "http://127.0.0.1:8091/api/regulations?limit=500"

#: DeepSeek 提到的条目（编号 + 主题）
CLAIMS = [
    ("Kepmen ESDM 365.K/2026", "矿业服务子公司/关联公司审批收紧，2026-09-18 生效"),
    ("Permen ESDM 12/2026", "优先矿区与民间采矿新规，修订 2025 年第 18 号"),
    ("Permen ESDM 7/2026", "矿业经营风险管理标准，2026-06 生效，取代 2021 年第 5 号"),
    ("镍矿计价规则调整 2026-04", "修正系数 17%→30%，纳入钴铁伴生金属（**行业分析报道，非官方**）"),
    ("Permen LH/BPLH 7/2026", "NDC 实施条例，2026-06 生效"),
    ("Permen LH/BPLH 3/2026", "环境状况信息系统，2026-04 生效"),
    ("Permen LH/BPLH 8/2026", "红树林生态系统管理，2026-06 生效"),
]


def norm_num(s: str) -> str:
    s = s.upper().replace(" ", "")
    s = re.sub(r"[^\dA-Z/\.]", "", s)
    return s


def main() -> int:
    try:
        with urllib.request.urlopen(API, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        print(f"取不到中台数据: {type(exc).__name__} {exc}")
        return 1

    items = data.get("items") or []
    print(f"中台法规库 {len(items)} 条\n")
    have = []
    for it in items:
        num = f"{it.get('citation') or ''} | {it.get('number') or ''}/{it.get('year') or ''}"
        have.append(norm_num(num))

    print(f"{'DeepSeek 说的':46s} {'本地库':10s}")
    print("-" * 70)
    verified = unverified = 0
    for cite, desc in CLAIMS:
        key = norm_num(cite)
        #: 用「数字/年份」这种稳定片段匹配
        frag = re.sub(r"[^\d/]", "", key)
        hit = any(frag and frag[:9] in h for h in have) or any(
            d in h for d in re.findall(r"\d{1,3}/20\d{2}", key) for h in have)
        mark = "✅ 命中" if hit else "❌ 未找到"
        if hit:
            verified += 1
        else:
            unverified += 1
        print(f"{cite:46s} {mark}")
        print(f"    {desc}")

    print(f"\n核实结果：命中 {verified} · 未找到 {unverified}")
    print("\n结论：")
    if unverified:
        print(f"  有 {unverified} 条在本地 34 条库里找不到 → 标 unverified，")
        print("  可以进 RAG 作为『待核实线索』，但**不能进 SFT 当事实**。")
    print("  『镍矿计价规则调整』那一条 DeepSeek 自己就标了『行业分析报道』→ 必须标 non-official。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
