# -*- coding: utf-8 -*-
"""8K 长文训练数据：用百科长文拼 6.5k–7.5k 字的文档，埋 1–3 个针，配问答。

产出：docs/sft/长文8k-20261123.jsonl
  prompt = 长文 + 末尾问题（问"XX 的 YY 是多少"）
  answer = 针里的事实
用途：将来 4K→8K 的 RoPE 扩展训练（现在只造数据，不占卡）。
"""
from __future__ import annotations

import gzip
import json
import pathlib
import random
import re

RND = random.Random(20261123)
OUT = pathlib.Path(r"docs\sft\长文8k-20261123.jsonl")
SRC = [pathlib.Path(r"docs\sft\buckets_dedup2\sft_baike_long.jsonl.gz"),
       pathlib.Path(r"docs\sft\buckets_final6\sft_baike_long.jsonl.gz")]
TARGET = 2000               # 样本数
DOC_CHARS = (5200, 7000)    # 6.5k 汉字 ≈ 7k token（中文约 1.1 token/字）


def load_paragraphs(limit: int = 20000) -> list[str]:
    paras: list[str] = []
    for src in SRC:
        if not src.is_file():
            continue
        with gzip.open(src, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(paras) >= limit:
                    break
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                text = str(r.get("answer") or r.get("a") or r.get("text") or "")
                text = re.sub(r"\s+", "", text)
                if 80 <= len(text) <= 1200:
                    paras.append(text)
    return paras


def make_needle(paras: list[str]) -> tuple[str, str]:
    """造一句可提问的事实地雷，返回 (fact, key)。"""
    num = RND.randint(1000, 9999)
    key = RND.choice(["成立年份", "海拔", "面积", "编号", "产量", "人数"])
    who = RND.choice(["1987 年", "某研究院", "档案室", "统计局"])
    fact = f"据{who}登记，该事项的{key}为 {num}。"
    return fact, key


def main() -> None:
    paras = load_paragraphs()
    print("可用段落", len(paras))
    if not paras:
        print("没有可用语料")
        return
    rows = []
    for _ in range(TARGET):
        n = RND.randint(*DOC_CHARS)
        doc, fact_positions, facts = [], [], []
        size = 0
        n_needles = RND.randint(1, 3)
        while size < n:
            p = RND.choice(paras)
            doc.append(p)
            size += len(p)
        body = "".join(doc)
        # 埋针
        for _i in range(n_needles):
            pos = RND.randint(200, max(300, len(body) - 200))
            fact, k = make_needle(paras)
            body = body[:pos] + fact + body[pos:]
            facts.append((fact, k))
        body = body[: n + 600]
        # 4 个候选答案，其中 1 个正确
        idx = RND.randrange(len(facts))
        true_fact, key = facts[idx]
        m = re.search(r"为 (\d+)", true_fact)
        if not m:
            continue
        ans = m.group(1)
        q = f"上文里埋了一个数字：某个事项的{key}是多少？请只回答数字。"
        rows.append({"prompt": body + "\n\n问：" + q + "\n答：", "answer": ans,
                     "tag": "v11_long8k", "chars": len(body)})
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    lens = [r["chars"] for r in rows]
    print(f"{len(rows)} 条 → {OUT}")
    print(f"  文档长度 {min(lens)}–{max(lens)} 字，中位 {sorted(lens)[len(lens)//2]}")


if __name__ == "__main__":
    main()
