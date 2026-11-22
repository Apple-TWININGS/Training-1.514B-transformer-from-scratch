# -*- coding: utf-8 -*-
"""v8.11：把「已经做过的蒸馏数据」当主体，而不是 16% 的配角。

构成：
  · API 蒸馏主体 267,822 条（002 建的 v8_11_api.jsonl：56 个领域，已剔印尼/OSS/镍铁/象屿/公司制度/人设）
  · 口语 40,000 条（v8_10 里的 chat_multi_lccc，真·多轮中文口语，不要小说腔）
  · 文书 9,012 条（doc_write，书信 30 靠它）
  · 北京 2,590 · 城市 119 · 公司 217 · 美食 1,616（今天建的块，从 v8_10 里捞回来）
  · 单语 56 + 诚实 71（v8.10 里**漏掉**的两块，这次补上）
按 prompt 去重；人设词再筛一次。

用法：python ops/sft/_build_v8_11.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

API = pathlib.Path("/root/autodl-tmp/sft/v8_11_api.jsonl")
V810 = pathlib.Path("/root/autodl-tmp/sft/v8_10.jsonl")
MONO = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/单语-20261122.jsonl")
HONEST = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/单语与诚实-20261122.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_11.jsonl")

PERSONA = re.compile(r"陈深|老姚|夜神月|千亿参数|万卡集群|黑框眼镜|恐龙睡衣")
CHAT_CAP = 40_000
KEEP_FROM_V810 = ("doc_write", "beijing_", "city", "company", "recipe", "food", "monolingual", "honesty")


def load(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        print(f"  ⚠️ 缺 {path}")
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main() -> None:
    seen: set[str] = set()
    out: list[dict] = []
    stats: dict[str, int] = {}

    def add(rows: list[dict], name: str) -> None:
        n = 0
        for r in rows:
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if len(q) < 2 or len(a) < 2 or PERSONA.search(q + a):
                continue
            h = hashlib.sha1(q.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or name)})
            n += 1
        stats[name] = n
        print(f"  {name:26s} {n:>7d}")

    print("== 组装 ==")
    add(load(API), "api_主体")
    rows810 = load(V810)
    print(f"  v8_10 读入 {len(rows810):,}")
    add([r for r in rows810 if str(r.get("tag") or "") == "chat_multi_lccc"][:CHAT_CAP], "口语_lccc")
    for key in KEEP_FROM_V810:
        picked = [r for r in rows810
                  if str(r.get("tag") or "") == key or str(r.get("tag") or "").startswith(key + "_")
                  or (key == "beijing_" and str(r.get("tag") or "").startswith("beijing"))]
        if picked:
            add(picked, key)
    add(load(MONO), "单语")
    add(load(HONEST), "诚实")

    total_tok = sum(len(str(r["prompt"])) + len(str(r["answer"])) for r in out) / 1.6
    steps = int(total_tok / (8 * 1024))
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"\n合计 {len(out):,} 条 · 估算 {total_tok/1e6:.0f}M token · 打包后 1 遍 = {steps:,} 步")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
    print("分块：" + " · ".join(f"{k} {v}" for k, v in sorted(stats.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
