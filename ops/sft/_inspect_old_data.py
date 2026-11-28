# -*- coding: utf-8 -*-
"""盘点 002 上 V4/V9 时代的 SFT 数据包（tool/cot 占比），供"加料"用。"""
from __future__ import annotations

import collections
import json
import pathlib

CAND = [
    "/root/autodl-tmp/sft021/v8_15.jsonl",
    "/root/autodl-tmp/sft021/v8_15_plus.jsonl",
    "/root/autodl-tmp/sft/v8_11_api.jsonl",
    "/root/autodl-tmp/sft/v11_add_tool5k.jsonl",
    "/root/autodl-tmp/sft/V11_add_code_tool_20261125.jsonl",
]


def main() -> int:
    print("== sft021 dir ==")
    d = pathlib.Path("/root/autodl-tmp/sft021")
    if d.exists():
        for p in sorted(d.iterdir()):
            print(f"  {p.stat().st_size/1e6:8.1f} MB  {p.name}")
    for f in CAND:
        p = pathlib.Path(f)
        if not p.exists():
            print("MISSING", f)
            continue
        tags = collections.Counter()
        sample = {}
        n = 0
        for line in p.open(encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            n += 1
            t = str(r.get("tag") or "?")
            tags[t] += 1
            if ("tool" in t.lower() or "cot" in t.lower()) and t not in sample:
                sample[t] = r
        print(f"\n== {f} rows={n}")
        print("  tags:", tags.most_common(12))
        for t, r in list(sample.items())[:3]:
            print(f"  [{t}] Q: {str(r.get('prompt'))[:110]}")
            print(f"        A: {str(r.get('answer'))[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
