# -*- coding: utf-8 -*-
"""构建 d6c：d5c + 复用历史 SFT 数据（2026-11-26 晚，按用户要求从旧 SFT 里找数据）。

新增五块（全部来自已有数据，不新造模板）：
  fmt2     ← /root/autodl-tmp/sft/format_5k.json（messages 转 prompt/answer）取 2000
  honest2  ← /root/autodl-tmp/sft/honest_6k.json 取 1500
  tool2step← tool_sft_v1.jsonl + tool_gaps_600.jsonl（全量 ~1780）
  reason2  ← logic_cot_zh.jsonl 取 1500
  letter2  ← /root/autodl-tmp/sft/letter_sft_20261124.jsonl（939，全量）
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib

BASE = pathlib.Path("/root/autodl-tmp/ladder_d5c.jsonl")
SFT = pathlib.Path("/root/autodl-tmp/sft")
OUT = pathlib.Path("/root/autodl-tmp/ladder_d6c.jsonl")


def key(p: str, a: str) -> str:
    return hashlib.md5((p.strip() + "\x00" + a.strip()).encode("utf-8")).hexdigest()


def norm(p: str, a: str, tag: str) -> dict:
    return {"prompt": p.strip(), "answer": a.strip(), "tag": tag}


def from_messages(item) -> dict | None:
    try:
        msgs = ast.literal_eval(item["messages"]) if isinstance(item["messages"], str) else item["messages"]
    except Exception:
        return None
    q = a = ""
    for m in msgs:
        if m.get("role") == "user" and not q:
            q = m.get("content") or ""
        elif m.get("role") == "assistant" and q and not a:
            a = m.get("content") or ""
    if not q or not a:
        return None
    return norm(q, a, "fmt2")


def load_jsonl(p: pathlib.Path, tag: str, limit: int = 0) -> list[dict]:
    rows = []
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        p_ = r.get("prompt") or ""
        a_ = r.get("answer") or ""
        if p_ and a_:
            rows.append(norm(p_, a_, tag))
        if limit and len(rows) >= limit:
            break
    return rows


def main() -> int:
    base = [json.loads(l) for l in BASE.open(encoding="utf-8") if l.strip()]
    print(f"d5c: {len(base)} 条")
    adds: list[dict] = []
    # format
    d = json.loads((SFT / "format_5k.json").read_text(encoding="utf-8"))
    fmt = [x for x in (from_messages(it) for it in d["sft"][:5000]) if x]
    adds += fmt
    print(f"fmt2: {len(fmt)}")
    # honest
    d = json.loads((SFT / "honest_6k.json").read_text(encoding="utf-8"))
    hon = [norm(it["prompt"], it["answer"], "honest2") for it in d["sft"] if it.get("prompt") and it.get("answer")]
    adds += hon
    print(f"honest2: {len(hon)}")
    # tool
    tool = load_jsonl(SFT / "tool_sft_v1.jsonl", "tool2step") + load_jsonl(SFT / "tool_gaps_600.jsonl", "tool2step")
    adds += tool
    print(f"tool2step: {len(tool)}")
    # reason
    cot = load_jsonl(SFT / "logic_cot_zh.jsonl", "reason2", 5000)
    adds += cot
    print(f"reason2: {len(cot)}")
    # letters
    lp = SFT / "letter_sft_20261124.jsonl"
    biz = load_jsonl(SFT / "cot_zh_business_v1.jsonl", "reason2", 3000)
    adds += biz
    print(f"reason2biz: {len(biz)}")
    if lp.exists():
        lt = load_jsonl(lp, "letter2")
        adds += lt
        print(f"letter2: {len(lt)}")
    else:
        print("⚠️ 没找到 letter_sft_20261124.jsonl")

    seen = {key(r["prompt"], r["answer"]) for r in base}
    out = list(base)
    added = 0
    for r in adds:
        k = key(r["prompt"], r["answer"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
        added += 1
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"d6c: {len(out)} 条（新增 {added}）→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
