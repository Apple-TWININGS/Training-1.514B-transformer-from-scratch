"""逐 profile 覆盖率表（权威口径：扫真实 bin + 真实掩码）。

数据源优先级：
  `<HOME>/v21/v21_profile_tokens.json`  ← `_profile_audit.py` 实扫得到，**权威**
  `<HOME>/v21/v21_profiles.json`        ← 旧 kept_tokens，只在没有权威文件时兜底

为什么必须用实扫值：profiles.json 的 kept_tokens 与现在的掩码对不上，
code 差一倍（旧 11.5B / 实 6.4B），news 旧说 331M、实际 0。
采样器桶内权重按这个字段加权，用旧的等于给 code 多派一倍。

    python _profile_coverage.py --out <HOME>/repo/docs/_profile_coverage.md
"""
from __future__ import annotations

import argparse
import json
import pathlib

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_30B.json")
PROF = pathlib.Path("<HOME>/v21/v21_profiles.json")
AUTH = pathlib.Path("<HOME>/v21/v21_profile_tokens.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="<HOME>/repo/docs/_profile_coverage.md")
    a = ap.parse_args()

    q = json.loads(QUOTA.read_text())["by_bucket"]
    prof = json.loads(PROF.read_text())
    auth = json.loads(AUTH.read_text()) if AUTH.is_file() else {}

    def kept_of(n: str) -> int:
        if n in auth:
            return int(auth[n].get("masked_tokens") or 0)
        return int(prof[n].get("kept_tokens") or 0)

    total_q = sum(q.values())
    by_bucket: dict[str, list[str]] = {}
    for k, v in prof.items():
        b = v.get("bucket")
        if b:
            by_bucket.setdefault(b, []).append(k)

    md = ["# 逐 profile 覆盖率（30B 口径 · 实扫）", "",
          f"配额 **{total_q:,.0f}** token（{total_q/1e9:.2f}B）· 13 桶 · {len(prof)} profile",
          "",
          "可用量来自 `_profile_audit.py` 实扫（真实 bin × keep∩dedup_keep），"
          "不是 profiles.json 里那份过期的 kept_tokens。",
          "",
          "## 桶汇总", "",
          "| 桶 | 配额 | 实扫可用 | 覆盖 | profile |",
          "|---|---:|---:|---:|---:|"]

    rows = []
    for b in sorted(q, key=lambda x: -q[x]):
        names = by_bucket.get(b, [])
        kept = sum(kept_of(n) for n in names)
        ratio = kept / q[b] if q[b] else 0
        icon = "OK" if ratio >= 1 else "SHORT"
        md.append(f"| {b} | {q[b]/1e9:.3f}B | {kept/1e9:.3f}B | {icon} {ratio*100:.1f}% | {len(names)} |")
        rows.append((b, q[b], kept, names))

    md += ["", "## 逐 profile", "",
           "| profile | 桶 | v20 原始 | 实扫可用 | 保留率 | 分到 |",
           "|---|---|---:|---:|---:|---:|"]
    warn = []
    for b, bq, kept, names in rows:
        wsum = sum(max(1, kept_of(n)) for n in names) or 1
        for n in sorted(names, key=lambda x: -kept_of(x)):
            v20 = int(prof[n].get("v20_tokens") or 0)
            kt = kept_of(n)
            alloc = bq * kt / wsum
            frac = kt / v20 if v20 else 0
            if kt == 0 or frac < 0.5:
                warn.append((n, b, frac, v20, kt))
            mark = " !!" if (kt == 0 or frac < 0.5) else ""
            md.append(f"| `{n}` | {b} | {v20:,} | {kt:,} | {frac*100:.1f}%{mark} | {alloc/1e6:.1f}M |")

    md += ["", "## 需要处理的 profile（实扫 0，或保留率 < 50%）", ""]
    if warn:
        md += ["| profile | 桶 | 保留率 | v20 原始 | 实扫可用 | 问题 |", "|---|---|---:|---:|---:|---|"]
        for n, b, frac, v20, kt in sorted(warn, key=lambda x: x[2]):
            issue = "实扫 0 token（数据不在盘上）" if kt == 0 else "去重砍得狠"
            md.append(f"| `{n}` | {b} | {frac*100:.1f}% | {v20:,} | {kt:,} | {issue} |")
    else:
        md.append("无。")

    pathlib.Path(a.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:22]))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
