"""SFT 清洗（只删真问题，不碰误判项）。

抽检后的结论
------------
✅ 真问题，要处理：
   · 答案 < 30 字      —— `sft_kb_facts` 28,005 条（p50=13 字），教模型"只答一个词"
   · 问题 < 8 字       —— 893 条，信息不足
   · 答案 > 3,000 字   —— 265 条，超出 SFT 规范

🚫 误判，不动：
   · "目录型答案"（一、二、三 / 1. 2. 3.）—— 医学问答里是**结构化讲解**，是好答案
   · "格式垃圾"（标点占比高）—— 代码、竖式算术、工具调用 JSON 本来就多标点

    py _clean_sft.py --src docs/sft/buckets_dedup2 --out docs/sft/buckets_final5
"""
from __future__ import annotations

import argparse
import json
import pathlib

MIN_ANS, MAX_ANS, MIN_PROMPT = 30, 3000, 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"docs\sft\buckets_dedup2")
    ap.add_argument("--out", default=r"docs\sft\buckets_final5")
    a = ap.parse_args()

    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    total_in = total_out = 0
    report = []
    for f in sorted(src.glob("*.jsonl")):
        kept, drop = [], {"答案过短": 0, "问题过短": 0, "答案过长": 0}
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            p = (r.get("prompt") or "").strip()
            ans = (r.get("answer") or r.get("answer_zh") or "").strip()
            if len(ans) < MIN_ANS:
                drop["答案过短"] += 1
                continue
            if len(p) < MIN_PROMPT:
                drop["问题过短"] += 1
                continue
            if len(ans) > MAX_ANS:
                drop["答案过长"] += 1
                continue
            kept.append(r)

        dst = out / f.name
        with open(dst, "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        total_in += sum(1 for _ in open(f, encoding="utf-8") if _.strip())
        total_out += len(kept)
        report.append((f.name, len(kept), drop))
        if sum(drop.values()):
            print(f"  {f.name:34s} 保留 {len(kept):7,d}  剔除 {sum(drop.values()):6,d}  {drop}")

    print(f"\n合计 {total_in:,} → **{total_out:,}**（剔除 {total_in-total_out:,}，"
          f"{(total_in-total_out)/max(total_in,1)*100:.2f}%）")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
