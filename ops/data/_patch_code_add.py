# -*- coding: utf-8 -*-
"""把 code_add 1.8B 接进配额与训练器（2026-11-14 22:20）

配额：code 6.919→6.119(−0.8) · en_edu 2.0→1.0(−1.0) · +code_add 1.8B（总量不变）
训练器：BUCKETS 加 code_add；mix 里 decay 给 2.0（和 code 同权）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
TRAINER = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
NEW = "code_add"
NEW_TOK = 1_800_000_000
TAKE = {"code": 800_000_000, "en_edu": 1_000_000_000}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    q = json.loads(QUOTA.read_text(encoding="utf-8"))
    bb = q["by_bucket"]
    total = sum(bb.values())
    if NEW not in bb:
        for k, v in TAKE.items():
            before = bb[k]
            bb[k] = int(before - v)
            print(f"  {k:<10}{before/1e9:7.3f}B → {bb[k]/1e9:.3f}B")
        bb[NEW] = NEW_TOK
        print(f"  {NEW:<10}      +{NEW_TOK/1e9:.3f}B")
        after = sum(bb.values())
        print(f"  总量 {total/1e9:.3f}B → {after/1e9:.3f}B")
        assert abs(after - total) < 1, "总量变了"
    else:
        print(f"配额里已有 {NEW}")

    s = TRAINER.read_text(encoding="utf-8")
    if '"code_add"' not in s:
        anchor = '"code_gold": ["code_gold"],'
        if anchor not in s:
            raise SystemExit("BUCKETS 锚点没找到")
        s = s.replace(anchor, anchor + '\n    "code_add": ["code_add"],', 1)
        print("训练器 BUCKETS 已加 code_add")

    if a.apply:
        backup_q = QUOTA.with_name("v21_quota_ACTIVE.json.bak-codeadd")
        backup_t = TRAINER.with_name(TRAINER.name + ".bak-codeadd")
        if not backup_q.exists():
            shutil.copy2(QUOTA, backup_q)
        if not backup_t.exists():
            shutil.copy2(TRAINER, backup_t)
        QUOTA.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
        TRAINER.write_text(s, encoding="utf-8")
        print("✅ 已写入（重启后生效）")
    else:
        print("（dry-run）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
