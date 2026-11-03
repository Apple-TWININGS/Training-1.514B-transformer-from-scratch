"""把法律 QA 转成 SFT 桶格式并落盘（`sft_law_qa.jsonl`）。

三件事都要做：
  1. **源内去重**：4 个 arrow 文件里 3 个是同一份缓存（已在上一步剔掉 791,124 行）；
  2. **截断行剔除**：output 以「，：、因此」半句结尾的是生成被截断的，答案不完整；
  3. **和现有 SFT 交叉去重**：归一化精确哈希 + 开头 40 字前缀索引（廉价近重）。

为什么不用 MinHash-LSH 做近重：27 万条 × 3 万条，短 prompt 的 band 键大量碰撞，
候选集爆炸，实测 20 分钟跑不完。前缀索引对"同一问题换个说法"的命中够用，复杂度 O(1)。

    py convert_law_qa.py --src D:\\_work\\law_qa\\law_qa_all.jsonl \
        --sft docs\\sft\\buckets_final4 --out docs\\sft\\buckets_final4\\sft_law_qa.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys

BAD_END = ("，", "、", "：", "；", "但是", "因此", "所以", "根据", "由于", "因为", "如果")
WS = re.compile(r"\s+")
PREFIX_N = 40


def norm(s: str) -> str:
    return WS.sub("", s or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    sft_dir = pathlib.Path(a.sft)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"源唯一行 {len(rows):,}", flush=True)

    ex_hash: set[str] = set()
    ex_prefix: set[str] = set()
    per_file = collections.Counter()
    for f in sorted(sft_dir.glob("*.jsonl")):
        if f.name == pathlib.Path(a.out).name:
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            p = norm(d.get("prompt") or "")
            if not p:
                continue
            ex_hash.add(hashlib.md5(p.encode()).hexdigest())
            ex_prefix.add(p[:PREFIX_N])
            per_file[f.name] += 1
    print(f"现有 SFT prompt: {len(ex_hash):,} 条（{len(per_file)} 个桶）", flush=True)

    kept, drop = [], collections.Counter()
    seen: set[str] = set()
    seen_prefix: set[str] = set()
    for i, r in enumerate(rows, 1):
        ins = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not ins or not out:
            drop["空"] += 1
            continue
        if out.endswith(BAD_END):
            drop["截断"] += 1
            continue
        prompt = f"【法律咨询】{ins}" + (f"\n{inp}" if inp else "")
        n = norm(prompt)
        h = hashlib.md5(n.encode()).hexdigest()
        pre = n[:PREFIX_N]
        if h in seen:
            drop["源内重复"] += 1
            continue
        if h in ex_hash:
            drop["与现有SFT精确重复"] += 1
            continue
        if pre in ex_prefix or pre in seen_prefix:
            drop["同开头（近重）"] += 1
            continue
        seen.add(h)
        seen_prefix.add(pre)
        kept.append({"prompt": prompt, "answer": out,
                     "source": "chinese_law_rag_ft", "tag": "law_qa",
                     "reason": "法条问答（已去重）"})
        if i % 50000 == 0:
            print(f"  ...{i:,} 行 → 保留 {len(kept):,}", flush=True)
    print(f"保留 {len(kept):,} 条 · 剔除明细 {dict(drop)}", flush=True)

    outp = pathlib.Path(a.out)
    with open(outp, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {outp}  ({outp.stat().st_size/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
