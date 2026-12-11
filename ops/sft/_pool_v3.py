# -*- coding: utf-8 -*-
"""把 `.cache/code_sft_v2/` 下所有候选（新版 raw_*.jsonl + 旧数据修正产物）合成一个池子。

- 按「同题面规范化后完全一致」去重，先到先得（新版优先于 legacy）
- 只做结构字段检查，执行验证交给 `_verify_code_sft.py`
- 输出 `--out`（默认 work/pool.jsonl）+ 打印按语言/来源的分布

用法：
    python ops/sft/_pool_v3.py --cache .cache/code_sft_v2 --out work/pool.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

ROOT = L.ROOT


def norm(q: str) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / ".cache" / "code_sft_v2"))
    ap.add_argument("--out", default=str(ROOT / "work" / "pool.jsonl"))
    args = ap.parse_args()

    cache = Path(args.cache)
    files = sorted(cache.glob("raw_*.jsonl"))
    leg = cache / "legacy_fixed.jsonl"
    if leg.is_file():
        files.append(leg)
    print("候选文件:", [f.name for f in files])

    seen: set[str] = set()
    rows = []
    per_file = Counter()
    drop = Counter()
    for f in files:
        n = 0
        for line in f.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                drop["json"] += 1
                continue
            if not all(k in rec for k in ("q", "a", "tests", "lang", "src")):
                drop["field"] += 1
                continue
            k = norm(rec["q"])
            if not k:
                drop["empty_q"] += 1
                continue
            if k in seen:
                drop["dup_q"] += 1
                continue
            seen.add(k)
            rows.append(rec)
            n += 1
        per_file[f.name] = n
        print(f"  {f.name}: 新增 {n}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_lang = Counter(r["lang"] for r in rows)
    by_src = Counter(r["src"] for r in rows)
    print(f"\n池子 {len(rows)} 条 -> {out}")
    print("语言:", dict(by_lang))
    print("来源:", dict(by_src.most_common()))
    print("丢弃:", dict(drop))


if __name__ == "__main__":
    main()
