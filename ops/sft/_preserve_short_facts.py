"""把被 SFT 剔除的短事实存成 RAG 知识库（知识有用，只是不适合当 SFT 答案）。

原因：`sft_kb_facts` 里 28,005 条答案是「14年」「印度」「自然遗产」这种 13 字短语。
做 SFT 会教模型"只答一个词"；但作为 RAG 命中的事实条目是有价值的。
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path(r"docs\sft\buckets_final5\sft_kb_facts.jsonl")
OUT = pathlib.Path(r"docs\rag\kb_facts_short.jsonl")
MIN = 30


def main() -> int:
    kept = 0
    kept_ids = set()
    for line in open(SRC, encoding="utf-8"):
        if line.strip():
            try:
                r = json.loads(line)
                kept_ids.add((r.get("prompt") or "") + "\x00" + (r.get("answer") or ""))
            except Exception:
                continue

    out = pathlib.Path(OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    dropped = pathlib.Path(r"docs\sft\buckets_dedup2\sft_kb_facts.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for line in open(dropped, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            ans = (r.get("answer") or "").strip()
            key = (r.get("prompt") or "") + "\x00" + ans
            if key in kept_ids:
                continue                      #: 清洗后保留的，不重复存
            if len(ans) >= MIN:
                continue
            fh.write(json.dumps({"q": (r.get("prompt") or "").strip(),
                                 "a": ans,
                                 "source": r.get("source", ""),
                                 "kind": "fact_short"}, ensure_ascii=False) + "\n")
            n += 1
    print(f"短事实存为 RAG 知识 {n:,} 条 → {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
