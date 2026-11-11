# -*- coding: utf-8 -*-
"""把「格式规则样本」并入主 SFT 数据，并顺带核对 `--mix` 权重是否还成立。

为什么要单独一个脚本：训练器只认 `{"sft":[...]}` 打包格式（`_sft_from_ckpt_051.py:210`），
手工拼 JSONL 会直接崩。这里做三件事：

  ① 合并：main + rules → 一个 packed 文件（rules 的 tag 统一为 `format_rule`）
  ② 报 tag 分布：确认 `--mix` 里那些 tag（`code*` / `debug` / `default`…）都还在
  ③ 按 `--mix` 算一遍「实际采样份额」，不用等训练跑起来才发现权重打空

用法：
    python ops/sft/_merge_rules.py \
      --main /root/autodl-tmp/sft/pair_industrial_fmt.json \
      --rules /root/autodl-tmp/sft/rules_style_300.json \
      --out /root/autodl-tmp/sft/pair_industrial_fmt_rules.json \
      --mix '{"code*": 2.8, "debug": 2.8, "default": 1.0}'
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["sft"]


def row_weight(tag: str, mix: dict) -> float:
    """与 `ops/train/_sft_from_ckpt_051.py` 的 `row_weight` 同口径：
    精确匹配 > 最长前缀（`code*`） > default > 1.0；负值截到 0。"""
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
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix", default="")
    ap.add_argument("--rules-tag", default="format_rule")
    a = ap.parse_args()

    rows = load(a.main)
    rules = load(a.rules)
    for r in rules:
        r["tag"] = a.rules_tag
    rows.extend(rules)

    out = pathlib.Path(a.out)
    with out.open("w", encoding="utf-8") as fh:
        fh.write('{"sft": [\n')
        fh.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        fh.write("\n]}\n")
    print(f"合并 {len(rows):,} 条（主 {len(rows)-len(rules):,} + 规则 {len(rules):,}）→ {out} "
          f"({out.stat().st_size/2**20:.0f} MB)")

    # ② tag 分布
    dist = collections.Counter(r.get("tag", "?") for r in rows)
    print(f"\n{'tag':16s} {'条数':>10} {'占比':>8}")
    for k, v in dist.most_common(15):
        print(f"{k:16s} {v:10,} {100*v/len(rows):7.3f}%")

    # ③ mix 采样份额
    mix = json.loads(a.mix) if a.mix else {}
    if mix:
        tot = sum(row_weight(r.get("tag", ""), mix) for r in rows)
        per = collections.Counter()
        wsum = collections.Counter()
        for r in rows:
            w = row_weight(r.get("tag", ""), mix)
            wsum[r.get("tag", "?")] += w
            per[r.get("tag", "?")] += 1
        print(f"\n--mix 生效后的采样份额（总权重 {tot:,.0f}）：")
        for k in sorted(wsum, key=lambda x: -wsum[x])[:15]:
            print(f"  {k:16s} {100*wsum[k]/tot:7.2f}%   （原始占比 {100*per[k]/len(rows):6.3f}%，"
                  f"权重 ×{row_weight(k, mix):.2f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
