# -*- coding: utf-8 -*-
"""记忆/过拟合体检：比较模型输出与训练样本的 8-gram 重合度（2026-11-21）

用途：SFT 之后（尤其是小说臂 932 条 ×1.5 epoch）检查是否在背训练集。

用法：
  # 1) 先用模型生成一批回答（脚本或接口都行），存 jsonl：{"prompt":..., "answer":...}
  # 2) 跑本脚本
  python ops/sft/_check_memorize.py --train docs/sft/novel_style/nvl_train_final.jsonl \
      --gen gen_novel.jsonl --n 8

判定参考：
  · 最大重合 < 0.35：正常（学的是风格）
  · 0.35–0.6：偏高，需看是否只出现在少数样本
  · > 0.6：疑似逐句背诵，应降 lr 或减 epoch
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics


def shingles(s: str, n: int = 8) -> set[str]:
    s = re.sub(r"\s+", "", s or "")
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def load(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    train = [shingles(r.get("answer", ""), a.n) for r in load(pathlib.Path(a.train))]
    gens = load(pathlib.Path(a.gen))
    print(f"训练样本 {len(train)} 条 · 待检生成 {len(gens)} 条 · n-gram={a.n}")

    rows = []
    for g in gens:
        sig = shingles(g.get("answer", ""), a.n)
        if not sig:
            continue
        best = 0.0
        for t in train:
            if not t:
                continue
            inter = len(sig & t)
            if inter == 0:
                continue
            j = inter / len(sig | t)
            if j > best:
                best = j
                if best > 0.9:
                    break
        rows.append({"prompt": (g.get("prompt") or "")[:60], "overlap": round(best, 3)})

    if not rows:
        print("没有可评估的生成样本")
        return 1

    vals = [r["overlap"] for r in rows]
    print(f"重合度：中位 {statistics.median(vals):.3f} · 均值 {statistics.mean(vals):.3f} · 最大 {max(vals):.3f}")
    hi = [r for r in rows if r["overlap"] >= 0.6]
    mid = [r for r in rows if 0.35 <= r["overlap"] < 0.6]
    print(f"  ≥0.6（疑似背诵）{len(hi)} 条 · 0.35–0.6（偏高）{len(mid)} 条")
    for r in (hi + mid)[:8]:
        print(f"   {r['overlap']:.2f}  {r['prompt']}")
    if a.out:
        pathlib.Path(a.out).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print("明细 →", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
