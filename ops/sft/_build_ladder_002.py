# -*- coding: utf-8 -*-
"""在 002 上构建「干净阶梯」delivery d2c → d3c → d4c → d5c（2026-11-25）。

阶梯定义（每一级只加一组新块，且**从上一级清洗后的数据**继续，保证归因干净）：
  d2c = delivery2（v2 基线）清洗
  d3c = d2c + 领域 2,903 + 新工具 2,000 + 翻译 2,000 + 书信槽位 1,139   → 清洗
  d4c = d3c + 安全 3,000 + 逻辑 CoT 2,000 + 通识 6,000                 → 清洗
  d5c = d4c + 抗幻觉 3,000 + 科学机制 1,500                            → 清洗

输入（本脚本同目录上传到 002 的 /root/ladder_in/）：
  domain2k.jsonl, tool2k_new.jsonl, trans2k.jsonl, letter_slotfix.jsonl,
  safe_add4k.jsonl(safety+cot), gen_know6k.jsonl, halluc_add5c.jsonl(halluc+knowledge)

用法（在 002）：
  /root/miniconda3/bin/python /root/_build_ladder_002.py
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path("/root")
IN = ROOT / "ladder_in"
OUT = pathlib.Path("/root/autodl-tmp")
CLEAN = ROOT / "repo/ops/sft/_clean_delivery.py"
PY = "/root/miniconda3/bin/python"


def load(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def write(rows: list[dict], name: str) -> pathlib.Path:
    p = OUT / name
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


def clean(src: pathlib.Path, dst: pathlib.Path) -> str:
    r = subprocess.run([PY, str(CLEAN), "--in", str(src), "--out", str(dst), "--root", str(ROOT / "repo")],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"clean failed: {r.stderr[-300:]}")
    return r.stdout.strip().splitlines()[0]


def main() -> int:
    d2 = load(OUT / "v2_base.jsonl")   # v2 基线 88,557 行（不是 002 上旧的 delivery2）
    add3 = (load(IN / "domain2k.jsonl") + load(IN / "tool2k_new.jsonl")
            + load(IN / "trans2k.jsonl") + load(IN / "letter_slotfix.jsonl"))
    add4 = load(IN / "safe_add4k.jsonl") + load(IN / "gen_know6k.jsonl") + load(IN / "safety_interlock.jsonl")
    add5 = load(IN / "halluc_add5c.jsonl")
    print(f"d2 {len(d2)} | add3 {len(add3)} | add4 {len(add4)} | add5 {len(add5)}")

    p = write(d2, "ladder_d2.jsonl"); print("d2:", clean(p, OUT / "ladder_d2c.jsonl"))
    d2c = load(OUT / "ladder_d2c.jsonl")

    p = write(d2c + add3, "ladder_d3.jsonl"); print("d3:", clean(p, OUT / "ladder_d3c.jsonl"))
    d3c = load(OUT / "ladder_d3c.jsonl")

    p = write(d3c + add4, "ladder_d4.jsonl"); print("d4:", clean(p, OUT / "ladder_d4c.jsonl"))
    d4c = load(OUT / "ladder_d4c.jsonl")

    p = write(d4c + add5, "ladder_d5.jsonl"); print("d5:", clean(p, OUT / "ladder_d5c.jsonl"))
    d5c = load(OUT / "ladder_d5c.jsonl")

    import collections
    tags = {}
    for nm, rows in [("d2", d2c), ("d3", d3c), ("d4", d4c), ("d5", d5c)]:
        tags[nm] = collections.Counter(r["tag"] for r in rows)
        print(f"{nm}: {len(rows)} 行")
    for a, b in [("d2", "d3"), ("d3", "d4"), ("d4", "d5")]:
        delta = {k: tags[b][k] - tags[a][k] for k in set(tags[a]) | set(tags[b])
                 if tags[b][k] - tags[a][k] != 0}
        print(f"{a}→{b} {sum(tags[b].values()) - sum(tags[a].values()):+d} |",
              {k: v for k, v in sorted(delta.items(), key=lambda kv: -kv[1]) if v > 0})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
