"""版本感知去重：同一份审计报告散落在多个目录 → 每组只留最新最全的一份。

判据（严格按优先级）
--------------------
1. **版本号高**：V6 > V3 > V1（正则抓 V\\d+ / 第N版）
2. **日期新**：文件名里的 YYMMDD（251109）或 YYYY-MM-DD，其次正文首 500 字的年份
3. **正文长**：完整版 > 精简版（同等版本号时才比长度）
4. **路径浅**：同分时优先留在主目录（`2026安环审计\\` 优于 `达标认证\\...`）

旧版本（≤2024）不删，但打上 `legacy=true`，不进核心 SFT。

    py _dedupe_audit_versions.py --apply
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import shutil

IDX = [pathlib.Path(r"D:\_work\audit_text\_index.json"),
       pathlib.Path(r"D:\_work\audit_text_e\_index.json")]
OUT_DIR = pathlib.Path(r"D:\_work\audit_dedup")
VER = re.compile(r"[Vv]\.?\s*(\d+(?:\.\d+)?)")
DATE6 = re.compile(r"(?<!\d)(2[0-9])(\d{2})(\d{2})(?!\d)")
DATE_YMD = re.compile(r"(20[12]\d)[\-年\.](\d{1,2})[\-月\.](\d{1,2})")
YEAR_ANY = re.compile(r"(20[12]\d)")


def version_of(src: str) -> float:
    m = VER.search(src)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    #: 「修订版」「终稿」这类给个中等分
    if re.search(r"终稿|定稿", src):
        return 99.0
    if re.search(r"修订", src):
        return 50.0
    return 1.0


def date_of(src: str, body: str) -> int:
    """返回 YYYYMMDD 整数，抓不到就 0。"""
    m = DATE6.search(src)
    if m:
        yy, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mm <= 12 and 1 <= dd <= 31:
            return (2000 + yy) * 10000 + mm * 100 + dd
    m = DATE_YMD.search(src) or DATE_YMD.search(body[:500])
    if m:
        y, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mm <= 12 and 1 <= dd <= 31:
            return y * 10000 + mm * 100 + dd
    m = YEAR_ANY.search(src) or YEAR_ANY.search(body[:500])
    return int(m.group(1)) * 10000 if m else 0


def depth_of(src: str) -> int:
    return src.count("\\")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的复制保留集到 audit_dedup")
    a = ap.parse_args()

    rows = []
    for p in IDX:
        if p.is_file():
            rows += json.loads(p.read_text(encoding="utf-8"))
    print(f"索引 {len(rows):,} 篇")

    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        f = pathlib.Path(r["out"])
        try:
            body = "".join(f.read_text(encoding="utf-8", errors="replace").split())
        except Exception:
            continue
        if len(body) < 200:
            continue
        key = hashlib.md5(body[:200].encode()).hexdigest()
        r["_len"] = len(body)
        r["_ver"] = version_of(r["src"])
        r["_date"] = date_of(r["src"], body)
        r["_depth"] = depth_of(r["src"])
        r["_key"] = key
        r["_legacy"] = r["_date"] > 0 and r["_date"] < 20250101
        groups[key].append(r)

    print(f"聚成 {len(groups):,} 组")
    multi = sum(1 for v in groups.values() if len(v) > 1)
    print(f"  其中多版本组 {multi:,}（涉及 {sum(len(v) for v in groups.values() if len(v)>1):,} 篇）")

    keep, dropped = [], []
    for key, g in groups.items():
        #: 排序：版本高 → 日期新 → 正文长 → 路径浅
        g.sort(key=lambda r: (-r["_ver"], -r["_date"], -r["_len"], r["_depth"]))
        keep.append(g[0])
        dropped += g[1:]

    legacy = [r for r in keep if r["_legacy"]]
    print(f"\n保留 {len(keep):,} 篇 · 剔除 {len(dropped):,} 篇（同组副本）")
    print(f"  其中旧版（≤2024，标 legacy）{len(legacy):,} 篇")
    print(f"  保留集字数 {sum(r['_len'] for r in keep)/1e6:.1f}M · "
          f"约 {sum(r['_len'] for r in keep)/1.3/1e6:.1f}M token")

    print("\n抽样看几组保留结果：")
    for key, g in list(groups.items()):
        if len(g) > 2:
            print(f"  组内 {len(g)} 篇 → 保留: {g[0]['src'][:64]}")
            print(f"      （v{g[0]['_ver']:.0f} · {g[0]['_date']} · {g[0]['_len']:,}字）")
            for r in g[1:3]:
                print(f"      剔除: {r['src'][:60]} (v{r['_ver']:.0f} · {r['_date']} · {r['_len']:,}字)")
            break

    manifest = OUT_DIR / "_keep.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(
        {"total_in": len(rows), "groups": len(groups), "kept": len(keep),
         "dropped": len(dropped), "legacy": len(legacy),
         "keep": [{k: v for k, v in r.items() if not k.startswith("_")} |
                  {"ver": r["_ver"], "date": r["_date"], "len": r["_len"],
                   "legacy": r["_legacy"]} for r in keep]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {manifest}")

    if a.apply:
        n = 0
        for r in keep:
            src = pathlib.Path(r["out"])
            sub = OUT_DIR / (r["dir"] + ("_legacy" if r["_legacy"] else ""))
            sub.mkdir(parents=True, exist_ok=True)
            dst = sub / src.name
            k = 1
            while dst.exists():
                dst = sub / f"{src.stem}_{k}.txt"
                k += 1
            shutil.copy2(src, dst)
            n += 1
        print(f"已复制 {n:,} 篇到 {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
