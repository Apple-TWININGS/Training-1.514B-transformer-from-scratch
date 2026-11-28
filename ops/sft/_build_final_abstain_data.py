# -*- coding: utf-8 -*-
"""构建最终 abstain 臂数据：grounding + 多模板负例 + 40% 三类等权 replay。

输出 /root/autodl-tmp/ground_abstain_final_v1.jsonl
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

RND = random.Random(20261129)
NEG_TEMPLATES = [
    "资料中没有相关内容。",
    "现有材料未覆盖这一点。",
    "这需要查对应制度，我手上的资料没有。",
    "无法据此判断，建议补充原始条款。",
    "提供的资料里没有这部分规定。",
    "我查不到相关依据，不能凭空回答。",
    "资料不足，建议核对正式文件后再确认。",
    "这一点在现有资料中找不到出处。",
]


def read(p: str):
    out = []
    for line in open(p, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("prompt") and r.get("answer"):
            out.append(r)
    return out


def variant(text: str, idx: int) -> str:
    if "资料中没有相关内容" not in text and "没有关于" not in text:
        return text
    h = int(hashlib.sha1((text + str(idx)).encode()).hexdigest(), 16)
    base = NEG_TEMPLATES[h % len(NEG_TEMPLATES)]
    return base


def main() -> None:
    root = pathlib.Path("/root/autodl-tmp")
    ground = read(str(root / "grounding_sft_v2.jsonl"))
    abst = read(str(root / "abstain_block_v2.jsonl"))
    chat = read(str(root / "ladder_chatfix_b100.jsonl"))
    legal = read(str(root / "ladder_legal_boost.jsonl"))

    # 负例多模板
    abst2 = []
    for i, r in enumerate(abst):
        r = dict(r)
        r["answer"] = variant(r["answer"], i)
        abst2.append(r)

    # replay：知识/工具/领域 ~1:1:1（40% 总量）
    def pick_by(rows, kw, n):
        pool = [r for r in rows if any(k in str(r.get("tag", "")).lower() for k in kw)]
        RND.shuffle(pool)
        return pool[:n]

    n_each = 1380
    r_know = pick_by(chat, ["knowledge", "know", "biz", "english"], n_each)
    r_tool = pick_by(chat, ["tool"], n_each)
    r_dom = pick_by(legal, ["legal", "contract", "law", "audit", "biz"], n_each)
    replay = r_know + r_tool + r_dom

    rows = ground + abst2 + replay
    seen, out = set(), []
    for r in rows:
        k = (r["prompt"], r["answer"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    outpath = root / "ground_abstain_final_v1.jsonl"
    outpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    import collections
    print("rows:", len(out), "| grounding", len(ground), "abstain", len(abst2),
          "replay", len(replay), "| replay tags:",
          collections.Counter(str(r.get("tag", "?")) for r in replay).most_common(6))


if __name__ == "__main__":
    main()
