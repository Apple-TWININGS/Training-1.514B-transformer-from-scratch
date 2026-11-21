# -*- coding: utf-8 -*-
"""v8.1 数据构建（2026-11-21）：补齐 api_gen 未进的部分 + 抽 3,000 条【详答】

输入：
  /root/autodl-tmp/sft/v8.jsonl                  （321,780 行，基准）
  /root/autodl-tmp/backup021/api_gen/*.jsonl     （API 生成，41% 已进 v8）
输出：
  /root/autodl-tmp/sft/v8_1.jsonl
  /root/autodl-tmp/sft/v8_1_stats.json
规则：
  · 用「prompt 前 120 字去空白」的 sha1 判重
  · 未进的 api_gen 行，tag = "api_<文件名>"，全部并入
  · 答案 300–600 字的，另抽 3,000 条加【详答】前缀（tag=verbose）
"""
from __future__ import annotations

import glob
import hashlib
import json
import pathlib
import random

V8 = pathlib.Path("/root/autodl-tmp/sft/v8.jsonl")
API = pathlib.Path("/root/autodl-tmp/backup021/api_gen")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_1.jsonl")
STATS = pathlib.Path("/root/autodl-tmp/sft/v8_1_stats.json")
VERBOSE_N = 3000


def h(s: str) -> str:
    t = "".join(str(s).split())[:120]
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    v8 = [json.loads(l) for l in V8.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = {h(r.get("prompt") or "") for r in v8}
    print(f"v8 {len(v8):,} 行 · 去重 prompt {len(seen):,}")

    added, verbose_pool = [], []
    per_file = {}
    for p in sorted(glob.glob(str(API / "*.jsonl"))):
        name = pathlib.Path(p).stem
        n_new = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                pr = str(r.get("prompt") or r.get("q") or "").strip()
                ans = str(r.get("answer") or r.get("response") or "").strip()
                if not pr or not ans:
                    continue
                key = h(pr)
                if key in seen:
                    continue
                seen.add(key)
                row = {"prompt": pr, "answer": ans, "tag": f"api_{name}", "src": "api_gen"}
                added.append(row)
                n_new += 1
                if 300 <= len(ans) <= 600:
                    verbose_pool.append({"prompt": "【详答】" + pr, "answer": ans,
                                         "tag": "verbose", "src": f"api_{name}"})
        per_file[name] = n_new
        print(f"  {name:<28} 新增 {n_new:,}")

    rnd = random.Random(20261121)
    rnd.shuffle(verbose_pool)
    verbose = verbose_pool[:VERBOSE_N]

    rows = v8 + added + verbose
    rnd.shuffle(rows)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    STATS.write_text(json.dumps({
        "v8": len(v8), "added_api": len(added), "verbose": len(verbose),
        "total": len(rows), "per_file": per_file,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n并入 {len(added):,} 条 API + {len(verbose):,} 条【详答】 → 总计 {len(rows):,} 行")
    print(f"文件 {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
