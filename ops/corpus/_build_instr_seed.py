#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""构建 `instr_seed`：预训练里掺的指令种子（0.5% ≈ 1.5 亿 token）。

用户 2026-11-01：选方案 A，比例 **0.5%**。

配方（只放“问答型知识/推理/代码/工具/危机支持”，不放人设/创作/制度）
---------------------------------------------------------------------
    kb_facts + kb_baike   50%
    reason_cot            20%
    code + code_zh        15%
    tool                  10%
    safety（危机支持类）   5%

输出：`/root/autodl-tmp/data/instr_seed/instr_seed-000.bin`（uint16, EOS=1 前缀, 4096 切块）
"""
from __future__ import annotations

import json
import pathlib
import random

import numpy as np

D = pathlib.Path("/root/autodl-tmp/data/buckets_final4")
OUT = pathlib.Path("/root/autodl-tmp/data/instr_seed")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
TARGET = 210_000_000           #: 0.5% of 30B
MIX = {
    "kb_facts": 0.30, "kb_baike": 0.20,
    "reason_cot": 0.20,
    "code": 0.09, "code_zh": 0.06,
    "tool": 0.10,
    "safety": 0.05,
}
CRISIS = ("自杀", "轻生", "不想活", "撑不住", "活不下去", "伤害自己", "抑郁")


def main() -> int:
    import sys
    sys.path.insert(0, "/root/repo")
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261101)
    tokens = rows = 0
    fh = open(OUT / "instr_seed-000.bin", "wb")
    stats = {}
    for name, frac in MIX.items():
        #: buckets 目录里的实际文件名带 `sft_` 前缀（sft_kb_facts.jsonl），
        #: 早先只找 `{name}.jsonl` 所以七个桶全部报「缺」，生成 0 token。
        p = next((c for c in (D / f"{name}.jsonl", D / f"sft_{name}.jsonl")
                  if c.is_file()), None)
        if p is None:
            print(f"  缺 {name}（找过 {name}.jsonl 和 sft_{name}.jsonl）")
            continue
        pool = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if name == "safety":
            pool = [r for r in pool if any(k in r["prompt"] for k in CRISIS)]
        if not pool:
            continue
        want = int(TARGET * frac)
        got = 0
        added = 0
        while got < want:
            r = pool[rng.randrange(len(pool))]
            text = str(r.get("prompt") or "") + str(r.get("answer") or "")
            ids = tk.encode(text).ids
            if not ids:
                continue
            for i in range(0, len(ids), 4096):
                seg = ids[i:i + 4096]
                fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
                got += len(seg) + 1
            added += 1
        tokens += got
        rows += added
        stats[name] = {"tokens": got, "rows": added, "pool": len(pool)}
        print(f"  {name:<12}{got / 1e6:>8.1f}M token · {added:>7,} 行（池 {len(pool):,}）", flush=True)
    fh.close()
    st = {"profile": "instr_seed", "tokens": tokens, "rows": rows, "mix": MIX,
          "shards": [{"file": "instr_seed-000.bin", "tokens": tokens}], "per_bucket": stats}
    (OUT / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {rows:,} 行 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
