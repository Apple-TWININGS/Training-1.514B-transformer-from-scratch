# -*- coding: utf-8 -*-
"""构建 v7 训练集：v6c 干净集 + 领域增强 + 常识库 QA + 知识注入（2026-11-20）

设计目标：**soft_v5 的领域配方 + V6d 的干净配比**，用在 75% 基座上。

组成（可调）：
  base    v6c.jsonl（254,810，长答 1×、知识桶 45k）      ×1
  domain  演示领域集（654 行，OSS/象屿）                  ×3
  gk      常识库 807 条 → QA 对                           ×2
  inject  知识注入（p=0 题 + 题库标准答案）               ×2（可选）

用法（在 021 上跑）：
  python ops/sft/_build_v7.py \
      --base /root/autodl-tmp/sft/v6c.jsonl \
      --domain /root/autodl-tmp/sft/demo_domain.jsonl \
      --gk web/demo-chat/gk.json \
      --inject /root/autodl-tmp/sft/know_inject.jsonl \
      --out /root/autodl-tmp/sft/v7.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random


def read_jsonl(p: pathlib.Path) -> list[dict]:
    if not p or not p.exists():
        return []
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def gk_pairs(gk_path: pathlib.Path) -> list[dict]:
    d = json.loads(gk_path.read_text(encoding="utf-8"))
    pairs = []
    for e in d.get("entries", []):
        al = (e.get("aliases") or [])
        if not al or not e.get("a"):
            continue
        q = al[0]
        pairs.append({"tag": "gk", "prompt": f"问：{q}\n答：", "answer": e["a"]})
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--gk", default="web/demo-chat/gk.json")
    ap.add_argument("--inject")
    ap.add_argument("--domain-rep", type=int, default=3)
    ap.add_argument("--gk-rep", type=int, default=2)
    ap.add_argument("--inject-rep", type=int, default=2)
    ap.add_argument("--tool-rep", type=float, default=2.0,
                    help="工具类样本上采样倍数（tool / tool_json）")
    ap.add_argument("--safety-rep", type=float, default=2.0,
                    help="安全拒答样本上采样倍数（danger_refuse2 / eq_safety / refusal）")
    ap.add_argument("--code-rep", type=float, default=1.5,
                    help="代码样本上采样倍数（code_exec / code_bank300 / code_textbook）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = read_jsonl(pathlib.Path(a.base))
    domain = read_jsonl(pathlib.Path(a.domain)) if a.domain else []
    inject = read_jsonl(pathlib.Path(a.inject)) if a.inject else []
    gk = gk_pairs(pathlib.Path(a.gk)) if a.gk else []

    rows = []
    #: 工具类上采样：格式敏感任务需要更高占比
    def _upsample(rows, tags, rep, seed):
        pool = [r for r in rows if r.get("tag") in tags]
        extra = int(len(pool) * max(0.0, rep - 1.0))
        if extra and pool:
            return rows + random.Random(seed).sample(pool, min(extra, len(pool))), len(pool), extra
        return rows, len(pool), 0

    base, n_tool, add_tool = _upsample(base, ("tool", "tool_json"), a.tool_rep, 7)
    base, n_safe, add_safe = _upsample(base, ("danger_refuse2", "eq_safety", "refusal"), a.safety_rep, 11)
    base, n_code, add_code = _upsample(base, ("code_exec", "code_bank300", "code_textbook", "code_repo"), a.code_rep, 13)
    print(f"工具 {n_tool} → +{add_tool} · 安全 {n_safe} → +{add_safe} · 代码 {n_code} → +{add_code}")
    rows += base
    rows += domain * a.domain_rep
    rows += gk * a.gk_rep
    rows += inject * a.inject_rep
    random.Random(20261120).shuffle(rows)

    cnt = collections.Counter(r.get("tag", "?") for r in rows)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"v7 总行数 {len(rows)} → {a.out}")
    print(f"  base   {len(base):>7} ×1")
    print(f"  domain {len(domain):>7} ×{a.domain_rep}")
    print(f"  gk     {len(gk):>7} ×{a.gk_rep}")
    print(f"  inject {len(inject):>7} ×{a.inject_rep}")
    print("  tag 分布（前 12）:", cnt.most_common(12))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
