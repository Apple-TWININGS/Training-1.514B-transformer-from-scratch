# -*- coding: utf-8 -*-
"""从代码版 SFT 里抽 N 条真实代码样本，混进工业版（方案 C：靠真实样本而不是重复采样加权）。

为什么要这么做：工业版里代码类只有 1.3 万条（2.2%），靠 `code*: 2.8` 加权最多到 6.7%，
提到 6.4 倍又会把同一条样本重复看 6 遍。抽真实样本混入既能提到目标份额，又不会过拟合。

用法：
    python ops/sft/_mix_code_into_industrial.py \
      --main /root/autodl-tmp/sft/pair_industrial_fmt_rules.json \
      --code /root/autodl-tmp/sft/pair_code_fmt.json \
      --n 50000 \
      --out /root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json \
      --weights 1.0 1.32 2.8
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["sft"]


def row_weight(tag, mix):
    if not mix:
        return 1.0
    if tag in mix:
        w = mix[tag]
    else:
        best, w = -1, None
        for k, v in mix.items():
            if k.endswith("*") and tag.startswith(k[:-1]) and len(k) > best:
                best, w = len(k), v
        if w is None:
            w = mix.get("default", 1.0)
    return max(0.0, float(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--weights", nargs="+", type=float, default=[1.0, 1.32, 2.8])
    a = ap.parse_args()

    main_rows = load(a.main)
    code_rows = load(a.code)

    #: 优先抽 code* 标签，不够再用其它 tag 补
    code_tags = [r for r in code_rows if str(r.get("tag", "")).startswith("code")
                 or r.get("tag") == "debug"]
    other = [r for r in code_rows if r not in code_tags]
    print(f"主 {len(main_rows):,} 条 · 代码池 {len(code_rows):,} 条"
          f"（code* {len(code_tags):,} / 其它 {len(other):,}）")

    rng = random.Random(a.seed)
    rng.shuffle(code_tags)
    picked = code_tags[:a.n]
    if len(picked) < a.n:
        rng.shuffle(other)
        picked += other[:a.n - len(picked)]
    print(f"抽取 {len(picked):,} 条（code* {sum(1 for r in picked if str(r.get('tag','')).startswith('code') or r.get('tag')=='debug'):,}）")

    rows = main_rows + picked
    out = pathlib.Path(a.out)
    with out.open("w", encoding="utf-8") as fh:
        fh.write('{"sft": [\n')
        fh.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        fh.write("\n]}\n")
    print(f"写出 {len(rows):,} 条 → {out} ({out.stat().st_size/2**20:.0f} MB)")

    dist = collections.Counter(r.get("tag", "?") for r in rows)
    n_code = sum(v for k, v in dist.items() if k.startswith("code") or k == "debug")
    print(f"代码类原始占比 {100*n_code/len(rows):.2f}%（{n_code:,} 条）")

    print(f"\n{'code* 权重':>10} {'code* 采样份额':>14}   law_qa/cot_math/medical")
    for w in a.weights:
        mix = {"code*": w, "debug": w, "default": 1.0}
        tot = sum(row_weight(r.get("tag", ""), mix) for r in rows)
        wc = sum(row_weight(r.get("tag", ""), mix) for r in rows
                 if str(r.get("tag", "")).startswith("code") or r.get("tag") == "debug")
        def share(tag):
            s = sum(row_weight(r.get("tag", ""), mix) for r in rows if r.get("tag") == tag)
            return 100 * s / tot
        print(f"{w:10.2f} {100*wc/tot:13.2f}%   "
              f"{share('law_qa'):5.2f} / {share('cot_math'):5.2f} / {share('medical'):5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
