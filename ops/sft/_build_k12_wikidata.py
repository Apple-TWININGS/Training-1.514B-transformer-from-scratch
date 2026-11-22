# -*- coding: utf-8 -*-
"""从 D:\\from-laptop\\_local_sources_bundle.jsonl 里切两块：
  · k12_text 8,000 条（K12 教材文本问答，之前从没喂进 SFT）
  · wikidata_qa 3,000 条（冷门事实密度）
去重（prompt sha1）+ 长度过滤，输出到 docs/sft/。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

SRC = pathlib.Path(r"D:\from-laptop\_local_sources_bundle.jsonl")
OUT_K12 = pathlib.Path(r"docs\sft\k12切片-20261122.jsonl")
OUT_WD = pathlib.Path(r"docs\sft\wikidata切片-20261122.jsonl")
CAP_K12, CAP_WD = 8000, 3000
RND = random.Random(20261122)


def main() -> None:
    k12, wd = [], []
    seen = set()
    for line in SRC.open(encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        tag = str(r.get("tag"))
        if tag not in ("k12_text", "wikidata_qa"):
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if len(q) < 4 or len(a) < 8:
            continue
        # K12 只留干净中文段落：中文占比 ≥60%、有完整句读、长度 30–400
        if tag == "k12_text":
            zh = sum(1 for ch in a if "\u4e00" <= ch <= "\u9fff")
            if zh / max(1, len(a)) < 0.6:
                continue
            if not any(ch in a for ch in "。！？"):
                continue
            if not (30 <= len(a) <= 400):
                continue
        elif len(a) > 1200:
            continue
        h = hashlib.sha1(q.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        item = {"prompt": q if q.startswith("问：") else ("问：" + q + "\n答："),
                "answer": a, "tag": "k12" if tag == "k12_text" else "wikidata"}
        (k12 if tag == "k12_text" else wd).append(item)

    RND.shuffle(k12)
    RND.shuffle(wd)
    k12 = k12[:CAP_K12]
    wd = wd[:CAP_WD]
    for path, rows in ((OUT_K12, k12), (OUT_WD, wd)):
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        lens = sorted(len(r["answer"]) for r in rows)
        print(f"  {path.name}: {len(rows)} 条（长度中位 {lens[len(lens)//2]}，最长 {lens[-1]}）")
    print("样例：")
    for r in k12[:2]:
        print("  ", r["prompt"][:50].replace("\n", " "), "→", r["answer"][:60].replace("\n", " "))


if __name__ == "__main__":
    main()
