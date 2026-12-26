#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 code_gold 接进 1.5B 训练（默认 dry-run，--apply 才改）2026-11-14 20:50

改动两处：
  1. 配额 <HOME>/v21/v21_quota_ACTIVE.json：加 code_gold 0.2B，从 code 里扣 0.2B
  2. 训练器 ops/train/_train_1b_v2.py：BUCKETS 加 code_gold；mix 的 decay 段给 1.0
改完必须重启训练才生效（quota 是启动时读的）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
TRAINER = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
NEW_BUCKET = "code_gold"
NEW_TOKENS = 200_000_000
DONOR = "code"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    q = json.loads(QUOTA.read_text(encoding="utf-8"))
    bb = q["by_bucket"]
    total = sum(bb.values())
    if NEW_BUCKET in bb:
        print(f"配额里已有 {NEW_BUCKET}={bb[NEW_BUCKET]/1e9:.3f}B")
    else:
        before = bb[DONOR]
        bb[DONOR] = int(before - NEW_TOKENS)
        bb[NEW_BUCKET] = NEW_TOKENS
        after = sum(bb.values())
        print(f"配额：{DONOR} {before/1e9:.3f}B → {bb[DONOR]/1e9:.3f}B")
        print(f"      + {NEW_BUCKET} {NEW_TOKENS/1e9:.3f}B")
        print(f"      总量 {total/1e9:.3f}B → {after/1e9:.3f}B（应相等）")
        assert abs(after - total) < 1, "总量被改了"

    s = TRAINER.read_text(encoding="utf-8")
    if '"code_gold"' not in s:
        old = '"en_edu": ["en_edu"],'
        if old not in s:
            raise SystemExit("BUCKETS 里找不到 en_edu 锚点")
        s = s.replace(old, old + '\n    "code_gold": ["code_gold"],', 1)
        print("训练器：BUCKETS 已加 code_gold")

    #: decay 段加权重（只改 decay，不在 base/mid 采样）
    marker = '"decay": {'
    if '"decay": {"code_gold"' in s:
        print("训练器：decay 里已有 code_gold")
    else:
        i = s.find(marker)
        if i < 0:
            raise SystemExit("找不到 decay 段")
        j = s.find('"', i + len(marker))
        s = s[:j] + '"code_gold": 1.0, ' + s[j:]
        print("训练器：decay 段已加 code_gold 1.0")

    if not a.apply:
        print("\n（dry-run，没有写文件。加 --apply 生效，然后重启训练）")
        return 0

    shutil.copy2(QUOTA, QUOTA.with_suffix(".json.bak-" + "codegold"))
    shutil.copy2(TRAINER, TRAINER.with_suffix(".py.bak-" + "codegold"))
    QUOTA.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
    TRAINER.write_text(s, encoding="utf-8")
    print("\n✅ 已写入配额与训练器（重启训练后生效）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
