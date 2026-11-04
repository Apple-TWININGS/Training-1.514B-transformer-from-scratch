"""合同 SFT 数据脱敏：清掉 PT 公司名泄露，输出可入库版本。

为什么不能盲目全局替换
----------------------
合同正文里 "PT" 是印尼「Perseroan Terbatas」（有限公司）的法定前缀，
真实存在大量 "PT XXX" 的**通用**写法。如果把所有 "PT " 都替换，
会把「PT 公司（一般指）」「PT 字样」这类正常表述也改坏。

做法
----
1. **先扫描**：列出所有 `PT` + 后续词的出现频次
2. **只替换确认是具体公司名的**（在泄露清单里）
3. 替换成占位符 `PT [甲方]` / `PT [乙方]` / `PT [第三方]`，保留合同结构
4. **验证**：替换后再扫一遍，确认清单里的名字一个不剩；同时确认正常词没被误改
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

SRC = pathlib.Path("/root/repo/docs/sft/_excluded/sft_contract_real_v1_leaky.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/sft_contract_real_clean.jsonl")
REPORT = pathlib.Path("/root/autodl-tmp/sft/contract_desens_report.json")

#: 已确认的泄露实体（来自之前审计的 5 种写法）
LEAKS = [
    "PT OBSIDIAN STAINLESS STEEL",
    "PT. OBSIDIAN STAINLESS STEEL",
    "PT OBSIDIAN",
    "PT. OSS",
    "PT OSS",
    "PT Agung Prima Nusantara",
    "PT. Agung Prima Nusantara",
    "PT KARYA",
    "PT. KARYA",
    "PT Pelabuhan",
    "PT. Pelabuhan",
]
#: 替换目标：结构化占位符（保留"这是一个有限公司实体"的语义）
PLACEHOLDER = "PT [相关方]"


def scan(text: str) -> collections.Counter:
    """扫描所有 PT xxx 形式，看还有哪些实体名。"""
    c = collections.Counter()
    for m in re.finditer(r"PT\.?\s+([A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\s&\.]{1,40})", text):
        tail = m.group(1).strip()
        first_two = " ".join(tail.split()[:3])
        c[first_two] += 1
    return c


def main() -> int:
    if not SRC.is_file():
        print(f"找不到 {SRC}")
        return 1

    rows = [json.loads(l) for l in SRC.open(encoding="utf-8") if l.strip()]
    print(f"载入 {len(rows):,} 条 · {SRC.name}")

    #: 1. 扫描
    blob = "\n".join((r.get("prompt") or "") + "\n" + (r.get("answer") or "") for r in rows)
    before = scan(blob)
    print(f"\n=== 替换前的 PT 实体（前 15）===")
    for name, n in before.most_common(15):
        print(f"  {n:5d}  PT {name}")

    #: 2. 替换（长串优先，避免 "PT OBSIDIAN" 先匹配掉 "PT OBSIDIAN STAINLESS STEEL"）
    replaced = collections.Counter()
    for r in rows:
        for field in ("prompt", "answer"):
            t = r.get(field) or ""
            for leak in sorted(LEAKS, key=len, reverse=True):
                if leak in t:
                    replaced[leak] += t.count(leak)
                    t = t.replace(leak, PLACEHOLDER)
            r[field] = t

    #: 3. 验证
    blob2 = "\n".join((r.get("prompt") or "") + "\n" + (r.get("answer") or "") for r in rows)
    residual = {leak: blob2.count(leak) for leak in LEAKS if leak in blob2}
    after = scan(blob2)

    print(f"\n=== 替换明细 ===")
    if replaced:
        for k, v in replaced.most_common():
            print(f"  {v:4d}  {k} → {PLACEHOLDER}")
    else:
        print("  没有命中清单中的实体（可能文件名过时或已处理）")

    print(f"\n=== 替换后残留检查 ===")
    if residual:
        print("  🔴 仍有残留:", residual)
    else:
        print("  ✅ 清单内实体 0 残留")

    print(f"\n=== 替换后仍存在的 PT 实体（前 10，判断是否正常通用词）===")
    for name, n in after.most_common(10):
        print(f"  {n:5d}  PT {name}")

    #: 4. 写盘
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    REPORT.write_text(json.dumps({
        "src": str(SRC), "items": len(rows),
        "replaced": dict(replaced), "residual": residual,
        "pt_entities_before": dict(before.most_common(30)),
        "pt_entities_after": dict(after.most_common(30)),
        "placeholder": PLACEHOLDER,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {OUT}（{OUT.stat().st_size/1e3:.0f} KB）")
    print(f"→ {REPORT}")
    return 0 if not residual else 2


if __name__ == "__main__":
    raise SystemExit(main())
