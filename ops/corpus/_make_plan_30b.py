"""用 30B 口径生成 plan 兼容文件，供 p0_check_masked.py 枚举 train 侧。

`p0_check_masked.py` 通过 `--plan` 里的 buckets[*].profiles[*].profile 遍历 train 文档；
官方的 `v21_plan.json` 只有 10 桶（旧口径），会让 ind / stem_text 的 val 篇
在 train 侧找不到任何可比对象 → 污染率被低估成 0。

    python _make_plan_30b.py --out <HOME>/v21/v21_plan_30b.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_30B.json")
PROFILES = pathlib.Path("<HOME>/v21/v21_profiles.json")
BUCKETS = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")

#: BUCKETS 的权威副本在训练器里；这里 import 出来而不是抄一份，抄一份必然漂
EXTRA = {"ind": ["ind"], "stem_text": ["stem_text"], "instr_seed": ["instr_seed"]}


def load_buckets() -> dict[str, list[str]]:
    import ast
    src = BUCKETS.read_text(encoding="utf-8")
    start = src.index("BUCKETS: dict[str, list[str]] = ")
    node = ast.parse(src[start:]).body[0]
    return ast.literal_eval(node.value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="<HOME>/v21/v21_plan_30b.json")
    a = ap.parse_args()

    q = json.loads(QUOTA.read_text())
    quota, avail = q["by_bucket"], q.get("available", {})
    prof = json.loads(PROFILES.read_text())
    buckets = load_buckets()

    out = {"buckets": {}, "note": "30B 口径，供污染检查枚举 train 侧"}
    for b, tok in quota.items():
        names = list(buckets.get(b) or EXTRA.get(b) or [])
        if not names:
            names = [b]
        prows = []
        for n in names:
            kept = int(prof.get(n, {}).get("kept_tokens") or avail.get(n) or 0)
            if kept:
                prows.append({"profile": n, "kept_tokens": kept})
        out["buckets"][b] = {"quota": tok, "profiles": prows}
        print(f"{b:12s} quota {tok:14,.0f} profiles {len(prows):2d}")
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("写出", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
