# -*- coding: utf-8 -*-
"""检索 + 拼 RAG 提示词（BM25，纯本地，2026-11-18）

用法：
  python ops/rag/search.py --q "招标 履约保证金" --top 3
  python ops/rag/search.py --q "RKEF 焙砂温度" --top 2 --prompt   # 直接输出可送模型的提示词
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib

import jieba

DEFAULT_INDEX = pathlib.Path(__file__).with_name("index.json.gz")
_CACHE: dict = {}


def load(path: pathlib.Path = DEFAULT_INDEX) -> dict:
    key = str(path)
    if key not in _CACHE:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        d["tf"] = [{w: t.count(w) for w in set(t)} for t in (c["tokens"] for c in d["chunks"])]
        _CACHE[key] = d
    return _CACHE[key]


def tokenize(s: str) -> list[str]:
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 or "\u4e00" <= w[0] <= "\u9fff"]


def search(q: str, top: int = 3, path: pathlib.Path = DEFAULT_INDEX,
           session: str = "") -> list[dict]:
    """BM25（k1=1.5, b=0.75）返回 [{doc, article, text, score}]。

    session 非空时，上传库里**只保留该会话**的块（正式库不受影响）。
    """
    d = load(path)
    n, avgdl, df, chunks = d["n"], d["avgdl"], d["df"], d["chunks"]
    #: 上传库按会话过滤：只保留当前会话的块（正式库的块没有 session 字段，全保留）
    keep = list(range(len(chunks)))
    if any("session" in c for c in chunks):
        keep = [i for i, c in enumerate(chunks)
                if not c.get("session") or (c.get("session") or "") == session]
    k1, b = 1.5, 0.75
    qtoks = tokenize(q)
    scores = [0.0] * len(chunks)
    for w in set(qtoks):
        if w not in df:
            continue
        idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
        for i in keep:
            tf = d["tf"][i]
            f = tf.get(w)
            if not f:
                continue
            dl = len(chunks[i]["tokens"])
            scores[i] += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
    #: 整句/短语原样命中 → 加 20 分（"分布式训练"这种专名靠这个压过泛词）
    phrase = q.strip().replace(" ", "")
    for i in keep:
        c = chunks[i]
        if not phrase or len(phrase) < 2:
            continue
        #: 题名命中权重最高（两数之和在标题里 vs 在正文的相关推荐里，差别很大）
        if phrase in (c.get("article") or "").replace(" ", ""):
            scores[i] += 30.0
        elif len(phrase) >= 4 and phrase in c["text"].replace(" ", ""):
            scores[i] += 8.0

    order = sorted(keep, key=lambda i: -scores[i])
    out, seen = [], set()
    for i in order:
        if scores[i] <= 0:
            break
        key = chunks[i]["text"][:40]
        if key in seen:
            continue
        seen.add(key)
        out.append({"doc": chunks[i]["doc"], "article": chunks[i]["article"],
                    "text": chunks[i]["text"], "score": round(scores[i], 2),
                    "path": chunks[i].get("path", "")})
        if len(out) >= top:
            break
    return out


def build_prompt(q: str, hits: list[dict], max_chars: int = 900) -> str:
    """把检索到的条款拼成 `问：… 答：` 的提示词；资料在前，问题在后。"""
    ctx, used = [], 0
    for h in hits:
        t = h["text"].strip()
        if used + len(t) > max_chars:
            t = t[: max(0, max_chars - used)]
        if not t:
            break
        src = f"《{h['doc']}{h['article']}》" if h["article"] else f"《{h['doc']}》"
        ctx.append(f"{src}{t}")
        used += len(t)
        if used >= max_chars:
            break
    return ("资料：\n" + "\n".join(ctx) + f"\n问：{q}\n答：")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--prompt", action="store_true", help="输出拼好的提示词")
    ap.add_argument("--index", default=str(DEFAULT_INDEX))
    a = ap.parse_args()
    hits = search(a.q, a.top, pathlib.Path(a.index))
    if not hits:
        print("（没有命中）")
        return
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {h['score']:>6} 《{h['doc']}》{h['article']}")
        print("    " + h["text"][:220].replace("\n", " "))
    if a.prompt:
        print("\n--- 提示词 ---")
        print(build_prompt(a.q, hits))


if __name__ == "__main__":
    main()
