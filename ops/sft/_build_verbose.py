# -*- coding: utf-8 -*-
"""详答数据构建（A 任务清单 + C 模板长答）（2026-11-21）

A：从 v8 抽 2,500 条短答样本，生成「扩写任务」清单，交给 API 生成 6–8 句版本
C：从 v8 里挑答案 ≥300 字的长答样本 20,000 条，加【详答】标记（不编内容，只练格式）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

V8 = pathlib.Path("/root/autodl-tmp/sft/v8.jsonl")
OUT_A = pathlib.Path("/root/autodl-tmp/sft/verbose_tasks_A.jsonl")
OUT_C = pathlib.Path("/root/autodl-tmp/sft/verbose_C.jsonl")

VERBOSE_PREFIX = "【详答】"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-a", type=int, default=2500)
    ap.add_argument("--n-c", type=int, default=20000)
    ap.add_argument("--min-c-len", type=int, default=300)
    a = ap.parse_args()

    rows, longs = [], []
    with V8.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ans = str(r.get("answer") or "")
            tag = r.get("tag") or ""
            if 40 <= len(ans) <= 260 and tag in ("know", "biz", "law", "notes", "gk", "multi"):
                rows.append(r)
            if len(ans) >= a.min_c_len:
                longs.append(r)

    rnd = random.Random(20261121)
    rnd.shuffle(rows)
    rnd.shuffle(longs)

    #: A：扩写任务（交给 API）
    out_a = []
    for i, r in enumerate(rows[: a.n_a], 1):
        out_a.append({
            "id": f"v{i:04d}",
            "q": str(r.get("prompt") or "").replace("问：", "").rsplit("答：", 1)[0].strip(),
            "base_answer": str(r.get("answer") or ""),
            "target": "6-8 句中文，250-450 字，保留原答案全部事实，不新增未经证实的信息",
        })
    OUT_A.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_a), encoding="utf-8")

    #: C：长答直接加【详答】标记
    out_c = []
    for r in longs[: a.n_c]:
        p = str(r.get("prompt") or "")
        out_c.append({"prompt": f"{VERBOSE_PREFIX}{p}", "answer": str(r.get("answer") or ""),
                      "tag": "verbose", "src": "c_template"})
    OUT_C.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_c), encoding="utf-8")

    print(f"A 任务 {len(out_a)} 条 → {OUT_A}")
    print(f"C 长答 {len(out_c)} 条（答案 ≥{a.min_c_len} 字）→ {OUT_C}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
