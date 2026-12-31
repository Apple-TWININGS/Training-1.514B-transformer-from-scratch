# -*- coding: utf-8 -*-
"""Clean v2 story data for the Qwen2.5-1.5B comfort project (2026-12-30).

Driven by the SFT audit (ops/audit/_audit_story_sft_20261230.py):
  * 老周/陈默 name saturation in the V44 general story pool -> excluded; general
    stories come from the V44d name-dropout domain (then filtered again).
  * 1,020 / 1,081 e2 E-drive fragments do not end on sentence punctuation ->
    only the 61 punctuated fragments are kept.
  * template artifacts (标题：《story》, 类型：..., 问：/答：) -> prompts cleaned or
    the row dropped.
  * e3 was 283 generic joke stories vs 141 AI->human rows -> generic humor is
    cut to 40 rows; AI->human comedy is the identity of e3.

Outputs:
  .cache/qwen_data/qwen_e2b_chenshen_clean.jsonl
  .cache/qwen_data/qwen_e3b_comedy_clean.jsonl
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import re

QD = pathlib.Path(__file__).resolve().parents[2] / ".cache" / "qwen_data"
END = re.compile(r"[。！？!?….…\"”’'」』》】）)\]）]\s*$")


def load(name):
    return [json.loads(l) for l in (QD / name).open(encoding="utf-8") if l.strip()]


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def clean_prompt(p: str) -> str:
    p = str(p).replace("\r", "").strip()
    p = re.sub(r"\n?\s*（?类型[：:][^）\n]*）?\s*$", "", p)
    p = re.sub(r"\n?\s*类型[：:].*$", "", p, flags=re.S)
    p = p.strip()
    return p


def write(rows, name):
    random.Random(1337).shuffle(rows)
    out = QD / name
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = {"rows": len(rows), "unique_answers": len({h(r["answer"]) for r in rows}),
          "answer_chars": sum(len(r["answer"]) for r in rows),
          "by_tag": dict(collections.Counter(r["tag"] for r in rows)),
          "老周_rows": sum(1 for r in rows if "老周" in r["answer"]),
          "陈深_rows": sum(1 for r in rows if "陈深" in r["answer"]),
          "夜神月_rows": sum(1 for r in rows if "夜神月" in r["answer"]),
          "not_end_punct": sum(1 for r in rows if not END.search(r["answer"]))}
    (QD / name.replace(".jsonl", ".summary.json")).write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {name}: {st}", flush=True)


def main() -> int:
    e2_old = load("qwen_e2_chenshen.jsonl")
    e3_old = load("qwen_e3_ai_human_comedy.jsonl")
    v44d = load("v44d_complete_name_dropout_domain.jsonl")

    # ---------- e2b ----------
    e2b = []
    seen = set()

    def add2(rows, tag, source, repeat=1):
        n = 0
        for r in rows:
            a = str(r["answer"]).strip()
            k = h(a)
            if k in seen:
                continue
            seen.add(k)
            for _ in range(repeat):
                e2b.append({"prompt": str(r["prompt"]).strip(), "answer": a, "tag": tag, "arm": "e2b", "source": source})
            n += 1
        return n

    # 陈深 universe chunks (from code to 人间 / 第二部 / 兄弟 / 牛马 / 穿越 ...)
    cu = [r for r in e2_old if r.get("tag") == "chenshen_universe"
          and r.get("source") != "穿越.txt"  # 45 chunks, 0 陈深 / 44 夜神月: it is a 夜神月 arc
          and END.search(str(r.get("answer", "")))]
    print("e2b chenshen_universe unique", add2(cu, "chenshen_universe", "v2", repeat=4), flush=True)

    # punctuated E-drive fragments only
    ed = [r for r in e2_old if r.get("tag") == "chenshen_edrive" and END.search(str(r.get("answer", "")))]
    print("e2b E-drive punctuated unique", add2(ed, "chenshen_edrive", "e_story_all", repeat=2), flush=True)

    # general stories from V44d name-dropout domain; drop 老周/陈默, Q&A templates,
    # bad titles; sample 700
    cand = []
    for r in v44d:
        p, a = str(r.get("prompt", "")).strip(), str(r.get("answer", "")).strip()
        if r.get("tag") in ("extra_story", "v7d_humor_story", "v7d_story_long"):
            continue
        if any(n in a for n in ("老周", "陈默")):
            continue
        if "标题：《story》" in p or "标题：《《" in p:
            continue
        if "问：" in p or "答：" in p:
            continue
        if not (180 <= len(a) <= 2600) or not END.search(a):
            continue
        p = clean_prompt(p)
        if not p:
            continue
        cand.append({"prompt": p, "answer": a})
    dedup = []
    se = set()
    for r in cand:
        k = h(r["answer"])
        if k in se:
            continue
        se.add(k)
        dedup.append(r)
    random.Random(1337).shuffle(dedup)
    gen = dedup[:500]
    print(f"e2b general candidates={len(cand)} unique={len(dedup)} sampled={len(gen)}", flush=True)
    add2(gen, "general_story", "v44d_name_dropout", repeat=1)

    # ---------- e3b ----------
    e3b = []
    seen3 = set()

    def add3(rows, tag, source, repeat=1):
        n = 0
        for r in rows:
            a = str(r["answer"]).strip()
            k = h(a)
            if k in seen3:
                continue
            seen3.add(k)
            for _ in range(repeat):
                e3b.append({"prompt": str(r["prompt"]).strip(), "answer": a, "tag": tag, "arm": "e3b", "source": source})
            n += 1
        return n

    ai = [r for r in e3_old if r.get("tag") == "ai_human_comedy" and END.search(str(r.get("answer", "")))]
    print("e3b AI->human unique", add3(ai, "ai_human_comedy", "v2", repeat=4), flush=True)

    # generic humor only as 40-row support; drop 老周
    hum = [r for r in e3_old if r.get("tag") == "humor_story" and "老周" not in str(r.get("answer", ""))]
    # dedupe and sample
    hd = []
    se3 = set()
    for r in hum:
        k = h(r["answer"])
        if k in se3:
            continue
        se3.add(k)
        hd.append(r)
    random.Random(1337).shuffle(hd)
    hd = hd[:40]
    print(f"e3b humor unique={len(se3)} sampled={len(hd)}", flush=True)
    add3(hd, "humor_story", "v7d_humor_story", repeat=1)

    write(e2b, "qwen_e2b_chenshen_clean.jsonl")
    write(e3b, "qwen_e3b_comedy_clean.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
