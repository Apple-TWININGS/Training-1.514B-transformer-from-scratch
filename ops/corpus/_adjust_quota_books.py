"""把 books_zh 提到 1.0%，量从 zh_web 让出（v3 → v4）。

依据：`books_zh` 可用 339,718,520 token（1,535 本 OCR 教材 + md_book + public_domain），
但 v3 只配了 138,120,324（0.46%）。教材是这批语料里单位 token 信息密度最高的
（算法导论、编译原理、CSAPP、离散数学、离散数学…），网页文本占 39.8% 已经是主力，
让 162M 出来不影响 zh_web 的配额兑现（它可用 12.69B > 配额 11.78B）。

    python _adjust_quota_books.py
"""
from __future__ import annotations

import json
import pathlib

V21 = pathlib.Path("<HOME>/v21")
SRC = V21 / "v21_quota_30B_v3.json"
PROF = V21 / "v21_profiles_v2.json"
OUT = V21 / "v21_quota_30B_v4.json"

TARGET_BOOKS = 300_000_000          #: 1.0% of 30B


def main() -> int:
    q = json.loads(SRC.read_text())["by_bucket"]
    prof = json.loads(PROF.read_text())
    avail: dict[str, int] = {}
    for v in prof.values():
        avail[v["bucket"]] = avail.get(v["bucket"], 0) + int(v["masked_tokens"])

    old_books = q["books_zh"]
    add = TARGET_BOOKS - old_books
    if add <= 0:
        print("books_zh 已经 >= 目标，跳过")
        return 0
    if avail.get("books_zh", 0) < TARGET_BOOKS:
        print(f"可用只有 {avail.get('books_zh', 0):,}，不够 {TARGET_BOOKS:,}；按可用封顶")
        add = avail["books_zh"] - old_books

    q["books_zh"] = old_books + add
    q["zh_web"] -= add

    print(f"books_zh {old_books:,} → {q['books_zh']:,}  (占 {q['books_zh']/sum(q.values())*100:.2f}%)")
    print(f"zh_web   {q['zh_web'] + add:,} → {q['zh_web']:,}  (可用 {avail['zh_web']:,})")
    print(f"合计 {sum(q.values()):,}")
    ok = all(avail.get(b, 0) >= v for b, v in q.items() if b not in ("instr_seed",))
    print("每个桶都够吗：", "是" if ok else "否")
    for b, v in sorted(q.items(), key=lambda x: -x[1]):
        if avail.get(b, 0) < v:
            print(f"  ⚠️ {b}: 配额 {v:,} > 可用 {avail.get(b, 0):,}")

    OUT.write_text(json.dumps({"by_bucket": q, "target": sum(q.values()),
                               "note": "books_zh 提到 1.0%，量从 zh_web 让出（v4）"},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print("→", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
