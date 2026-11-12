# -*- coding: utf-8 -*-
"""把 law_qa 从 212,994 条裁到 50,000 条（2026-11-12，用户批准）

思路：不是随机砍，而是**优先砍模板化答案**。
  法条问答里 63% 的答案以「是的，根据《X》第 N 条」开头、平均 270 字，
  而 bench300-v3 里一道法条题都没有 —— 这类数据占配额但不产生能力。
  做法：先保留全部「非模板」答案，不够再用模板答案补齐到 keep。

产物与输入同 schema（{"sft":[{prompt,answer,tag}]}），只改 law_qa 的条数。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re

TEMPLATE_RE = re.compile(r"^(是的[，,]?\s*)?(根据|依据|按照)《[^》]+》")


def is_template(ans: str) -> bool:
    a = str(ans or "").strip()
    return bool(TEMPLATE_RE.match(a)) or a.startswith("是的，根据")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/pair_industrial_v2_law50k.json")
    ap.add_argument("--tag", default="law_qa")
    ap.add_argument("--keep", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()

    print(f"读入 {a.inp} …", flush=True)
    d = json.load(open(a.inp, encoding="utf-8"))
    rows = d["sft"] if isinstance(d, dict) and "sft" in d else d
    print(f"  总条数 {len(rows):,}", flush=True)

    law = [r for r in rows if r.get("tag") == a.tag]
    other = [r for r in rows if r.get("tag") != a.tag]
    tpl = [r for r in law if is_template(r.get("answer", ""))]
    div = [r for r in law if not is_template(r.get("answer", ""))]
    print(f"  {a.tag}: {len(law):,}（模板 {len(tpl):,} · 非模板 {len(div):,}）", flush=True)

    rnd = random.Random(a.seed)
    if len(div) >= a.keep:
        kept_law = rnd.sample(div, a.keep)
    else:
        rnd.shuffle(tpl)
        kept_law = div + tpl[: a.keep - len(div)]
    rnd.shuffle(kept_law)

    out_rows = other + kept_law
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"sft": out_rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    tags = collections.Counter(r.get("tag", "?") for r in out_rows)
    print(f"\n写出 {a.out}")
    print(f"  总条数 {len(out_rows):,}（law_qa {len(kept_law):,}，删掉 {len(law)-len(kept_law):,}）")
    print("  tag top:", tags.most_common(10))
    print(f"  磁盘 {os.path.getsize(a.out)/2**20:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
