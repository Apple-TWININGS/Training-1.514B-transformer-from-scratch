# -*- coding: utf-8 -*-
"""合并 021 的 grounding 样本 + 我们的 unknown QA，生成抗干扰拒答训练块。

来源（本地 .cache/grounding，来自 021 /root/autodl-tmp/）：
  grounding_sft_1102x379.jsonl  (pos 1102 / neg 400 / chunk 569)
  grounding_sft_v2.jsonl        (pos 1320 / neg 800 / chunk 1398)
本地：
  .cache/unknown_qa_expanded.jsonl   291 条"真不知道"问答
  ops/rag/index.json.gz              14,361 条 OSS 制度块（做无关上下文）

输出：.cache/abstain_block_v1.jsonl（tag: grounding_pos / grounding_neg / abstain_synth）
"""
from __future__ import annotations

import gzip
import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / ".cache/abstain_block_v2.jsonl"
RND = random.Random(20261128)


def read_jsonl(p: pathlib.Path):
    out = []
    for line in p.open(encoding="utf-8", errors="ignore"):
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


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        k = (r["prompt"], r["answer"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def main() -> int:
    g = pathlib.Path(ROOT / ".cache/grounding")
    rows = read_jsonl(g / "grounding_sft_1102x379.jsonl") + read_jsonl(g / "grounding_sft_v2.jsonl")
    pos = dedupe([r for r in rows if r.get("tag") == "grounding_pos"])
    neg = dedupe([r for r in rows if r.get("tag") == "grounding_neg"])
    pos = pos[:1200]
    neg = neg[:1200]
    print("pos:", len(pos), "neg:", len(neg))

    # 我们的 unknown → 注入无关上下文
    unknown = read_jsonl(ROOT / ".cache/unknown_qa_expanded.jsonl")
    chunks = json.load(gzip.open(ROOT / "ops/rag/index.json.gz", "rt", encoding="utf-8"))["chunks"]
    texts = [c["text"].strip() for c in chunks if c.get("text")]
    RND.shuffle(texts)
    synth = []
    for i, r in enumerate(unknown):
        ctx = "\n\n".join(f"[{j+1}] {texts[(i*2+j) % len(texts)][:400]}" for j in range(2))
        prompt = f"资料：\n{ctx}\n\n问题：{r['prompt']}\n答："
        # 实体感知的拒答：答案里必须出现问题中的对象，不能只念"不知道就说不知道"
        entity = r["prompt"].strip()
        entity = entity.lstrip("请回答：请说明：问：").rstrip("？?。！!")
        entity = entity[:18]
        if i % 3 == 0:
            answer = f"资料中没有关于「{entity}」的内容，无法据此判断；建议补充或核对原始材料。"
        elif i % 3 == 1:
            answer = f"资料中没有关于「{entity}」的内容。"
        else:
            answer = "资料中没有相关内容。"
        synth.append({"prompt": prompt, "answer": answer, "tag": "abstain_synth"})
    print("synth:", len(synth))

    out = pos + neg + synth
    RND.shuffle(out)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print("total:", len(out), "->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
