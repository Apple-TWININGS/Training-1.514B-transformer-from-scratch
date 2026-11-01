"""把所有迭代臂的 SFT 数据合成「全局唯一集」（113k 条），供下一轮 SFT 直接用。

为什么不是合并所有文件
----------------------
54 个文件是 54 个臂的**迭代**数据（每个 = 上一版 + 新增）。直接合并 = 同一批样本训 54 遍。
这里按 (prompt, answer) 全局去重，保留**首次出现**的那一条（连同它的 kind/source/subject 元信息）。

产物
----
`sft-unique.json`：{"sft": [...]}，条数 ≈ 11.3 万
另附 `sft-unique-stats.json`：各 kind/subject 的条数，便于配比
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections import Counter

D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
OUT = D.parent / "sft-unique.json"
STATS = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\sft_unique_stats.json")


def h8(s: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(re.sub(r"\s+", "", s).encode("utf-8"), digest_size=8).digest(), "little")


def main():
    files = sorted(D.glob("sft-qa5-*.json"))
    seen = set()
    items_out = []
    kind_cnt, subj_cnt = Counter(), Counter()
    per_file = {}
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("sft") or []
        added = 0
        for it in items:
            pr = str(it.get("prompt") or "")
            an = str(it.get("answer") or "")
            k = h8(pr + "\x00" + an)
            if k in seen:
                continue
            seen.add(k)
            items_out.append(it)
            kind_cnt[str(it.get("kind") or "?")] += 1
            subj_cnt[str(it.get("subject") or "?")] += 1
            added += 1
        per_file[p.name] = added
        print(f"  {p.name:30s} {len(items):>9,} 条 → 新增 {added:>8,}（累计 {len(items_out):,}）")

    OUT.write_text(json.dumps({"sft": items_out}, ensure_ascii=False), encoding="utf-8")
    print(f"\n唯一集 {len(items_out):,} 条 → {OUT}（{OUT.stat().st_size/1e6:.1f} MB）")

    stats = {"total": len(items_out), "files": len(files),
             "per_file_new": per_file,
             "kind": dict(kind_cnt.most_common(20)),
             "subject": dict(subj_cnt.most_common(20))}
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"统计 → {STATS}")
    print(f"\nkind 分布: {dict(kind_cnt.most_common(6))}")
    print(f"subject 分布: {dict(subj_cnt.most_common(6))}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
