"""审计/法务语料质量检查：找**旧版本**、重复版本、文本噪声。

为什么专门查这个：这批文件里有"改之前的"版本，同一个制度/合同可能有 V1/V2/修订版并存。
直接全量灌进 SFT，模型会学到自相矛盾的内容。

查四件事
--------
1. **日期分布**：按文件名和正文里出现的年份/年月，看有多少是 2024 及更早（可能已废止）
2. **版本号**：文件名含 V1/V2/修订/版次 的，把同族归到一起
3. **近重**：正文前 200 字哈希相同/前缀 60 字相同的，判为同文档不同版本
4. **噪声**：正文里替换符/乱码/极短行的比例
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re

IDX = [pathlib.Path(r"D:\_work\audit_text\_index.json"),
       pathlib.Path(r"D:\_work\audit_text_e\_index.json")]
YEAR = re.compile(r"(20[12]\d)\s*[年\-/\.]?\s*(\d{1,2})?")
VER = re.compile(r"[（(]?\s*[Vv]\.?\s*(\d+(?:\.\d+)?)\s*[)）]?|第\s*([一二三四五六七八九十\d]+)\s*版|修订")
NOISE = re.compile(r"[\ufffd\u0000-\u0008\u000b-\u001f]")


def main() -> int:
    rows = []
    for p in IDX:
        if p.is_file():
            rows += json.loads(p.read_text(encoding="utf-8"))
    print(f"索引合计 {len(rows):,} 篇")

    years = collections.Counter()
    ver_docs = []
    sig_prefix: dict[str, list] = collections.defaultdict(list)
    sig_head: dict[str, list] = collections.defaultdict(list)
    noise_bad = []
    lens = []

    for r in rows:
        f = pathlib.Path(r["out"])
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        body = "".join(t.split())
        lens.append(len(body))
        #: 1. 年份（优先文件名，其次正文前 500 字）
        src = (r["src"] + " " + body[:500])
        ys = [int(m.group(1)) for m in YEAR.finditer(src) if 2015 <= int(m.group(1)) <= 2030]
        if ys:
            years[max(ys)] += 1
        #: 2. 版本号
        if VER.search(r["src"]):
            ver_docs.append(r["src"])
        #: 3. 近重
        if len(body) > 400:
            sig_prefix[hashlib.md5(body[:200].encode()).hexdigest()].append(r)
            sig_head[body[:60]].append(r)
        #: 4. 噪声比例
        if body and len(NOISE.findall(t)) / max(len(body), 1) > 0.002:
            noise_bad.append((r["src"], round(len(NOISE.findall(t)) / len(body), 4)))

    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0
    print(f"正文长度 p10 {p(.1):,} / p50 {p(.5):,} / p90 {p(.9):,} 字符")

    print("\n=== 1. 年份分布（按最新出现的年份）===")
    for y in sorted(years):
        print(f"  {y}: {years[y]:,} 篇")
    old = sum(v for k, v in years.items() if k <= 2024)
    print(f"  ⚠️ 2024 及更早的 {old:,} 篇（共 {sum(years.values()):,} 篇有年份）")

    print(f"\n=== 2. 文件名带版本号的 {len(ver_docs)} 篇 ===")
    for s in ver_docs[:8]:
        print("   ", s[:70])

    print("\n=== 3. 近重（同文档不同版本）===")
    dup_pairs = sum(1 for v in sig_prefix.values() if len(v) > 1)
    dup_docs = sum(len(v) for v in sig_prefix.values() if len(v) > 1)
    print(f"  前200字完全相同的组: {dup_pairs} 组 / 涉及 {dup_docs} 篇")
    for v in [x for x in sig_prefix.values() if len(x) > 1][:5]:
        print(f"    组内 {len(v)} 篇:")
        for r in v[:4]:
            print(f"      {r['src'][:66]}")

    print(f"\n=== 4. 噪声偏高 {len(noise_bad)} 篇 ===")
    for s, q in noise_bad[:6]:
        print(f"   {q:.4f}  {s[:64]}")

    out = pathlib.Path(r"D:\_work\audit_quality.json")
    out.write_text(json.dumps({
        "total": len(rows), "years": dict(years), "old_docs": old,
        "version_docs": len(ver_docs), "dup_groups": dup_pairs, "dup_docs": dup_docs,
        "noise_docs": len(noise_bad),
        "len_p50": p(.5),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
