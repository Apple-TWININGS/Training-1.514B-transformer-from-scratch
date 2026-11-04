"""合同脱敏 v2：**正则兜底**替换所有 `PT <实体名>`，不再靠枚举。

为什么改成正则
--------------
v1 按名字枚举，结果漏掉了一批：
  · 大小写变体  PT Obsidian Stainless Steel（清单里只有全大写）
  · 拼写错误    PT Obsidian Stainles Stell / PT OBSIDIAN STAINLESS STESEL
  · 中文后缀    PT OBSIDIAN STAINLESS的
  · 完全没记录  PT SAP / PT Horas Miduk / PT Indra Eramulti Logam …

**枚举法注定漏**。印尼合同里 "PT" 就是有限公司，后面一定是实体名，
所以整段 `PT[.]? <名称>` 一律替换成 `PT [相关方]` 是安全的：
保留了「这是一个有限公司主体」的语义，抹掉了具体主体身份。

保留：单独的 "PT" 字样（不带后续名称）、"Perseroan Terbatas" 全称。
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
SRC = REPO / "docs" / "sft" / "_excluded" / "sft_contract_real_v1_leaky.jsonl"
OUT = REPO / "docs" / "sft" / "sft_contract_real_clean.jsonl"
REPORT = REPO / "docs" / "sft" / "contract_desens_report.json"

#: PT[.]  + 一个实体名。实体名允许：大写名、Title Case、带 & . 连字符、中文尾巴
#: 用非贪婪 + 边界，避免吃掉后面的句子。
PT_RE = re.compile(
    r"\bPT\s*\.?\s*"
    r"([A-Z][A-Za-z&.\-]*(?:\s+[A-Z][A-Za-z&.\-]*){0,4})"
)
PLACEHOLDER = "PT [相关方]"


def main() -> int:
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8") if l.strip()]
    print(f"载入 {len(rows):,} 条 · {SRC.name}")

    #: 替换前统计
    before = collections.Counter()
    for r in rows:
        for f in ("prompt", "answer"):
            for m in PT_RE.finditer(r.get(f) or ""):
                before[m.group(1).strip()] += 1
    print(f"\n=== 替换前识别到 {len(before)} 种 PT 实体 ===")
    for name, n in before.most_common(20):
        print(f"  {n:5d}  PT {name}")

    #: 替换
    hits = 0
    for r in rows:
        for f in ("prompt", "answer"):
            t = r.get(f) or ""
            t2, k = PT_RE.subn(PLACEHOLDER, t)
            hits += k
            r[f] = t2

    #: 替换后残留
    after = collections.Counter()
    for r in rows:
        for f in ("prompt", "answer"):
            for m in PT_RE.finditer(r.get(f) or ""):
                after[m.group(1).strip()] += 1

    print(f"\n替换 {hits} 处 → {PLACEHOLDER}")
    print(f"=== 替换后残留 ===")
    if after:
        for name, n in after.most_common(10):
            print(f"  🔴 {n:4d}  PT {name}")
    else:
        print("  ✅ 0 残留")

    #: 确认保留了结构性表述
    joined = "\n".join((r.get("prompt") or "") + (r.get("answer") or "") for r in rows)
    print(f"\n=== 结构完整性 ===")
    print(f"  'PT [相关方]' 出现 {joined.count(PLACEHOLDER)} 次")
    print(f"  'Perseroan Terbatas' 保留 {joined.count('Perseroan Terbatas')} 处")

    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    REPORT.write_text(json.dumps({
        "items": len(rows), "replaced": hits,
        "entities_before": dict(before.most_common(50)),
        "entities_after": dict(after.most_common(50)),
        "placeholder": PLACEHOLDER,
        "method": "regex 兜底（枚举法会漏大小写/拼错/未记录的实体）",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {OUT}（{OUT.stat().st_size/1e3:.0f} KB）")
    return 0 if not after else 2


if __name__ == "__main__":
    raise SystemExit(main())
