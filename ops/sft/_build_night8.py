# -*- coding: utf-8 -*-
"""night8 数据：balance-tool（工具+COT 大臂 + 安全/身份 replay）与 unknown-only（抗幻觉专臂）。"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

RND = random.Random(20261128)
ROOT = pathlib.Path("/root/autodl-tmp")


def read_jsonl(p):
    out = []
    for line in pathlib.Path(p).open(encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            out.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or "row")})
    return out


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    RND.shuffle(out)
    return out


def build_balance_tool():
    base = read_jsonl(ROOT / "ladder_toolcot_v2.jsonl")
    seen = {hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest() for r in base}
    add = []
    # 安全/危机/身份：v5 safety 全部 + d4c 里 safety/crisis/identity/honest
    v5 = json.load(open("/root/autodl-tmp/sft/sft_pro_v5.json", encoding="utf-8"))
    v5rows = v5["sft"] if isinstance(v5, dict) else v5
    safety = [r for r in v5rows if str(r.get("tag") or "") == "safety"]
    RND.shuffle(safety)
    for r in safety[:6000]:
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            add.append({"prompt": q, "answer": a, "tag": "safety"})
    for r in read_jsonl(ROOT / "ladder_d4c.jsonl"):
        t = r["tag"]
        if any(k in t for k in ("safety", "crisis", "identity", "honest", "refusal", "empathy")):
            add.append({"prompt": r["prompt"], "answer": r["answer"], "tag": "replay_" + t})
        if len(add) >= 12000:
            break
    keep = []
    for r in add:
        k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        keep.append(r)
    rows = base + keep[:10000]
    out = ROOT / "ladder_balance_tool.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    steps = 10000 + 10000 * 257 // 8192 + 250
    (ROOT / "_balance_tool_steps.txt").write_text(str(steps), encoding="utf-8")
    print("balance-tool:", len(rows), "| steps:", steps, "| add:", len(keep[:10000]))


def build_unknown_only():
    rows = read_jsonl(ROOT / "ladder_honest_v2.jsonl")
    unk = [r for r in rows if r["tag"] == "unknown"]
    out = []
    for r in unk:
        out.append(r)
        out.append({"prompt": f"请回答：{r['prompt']}", "answer": r["answer"], "tag": "unknown"})
        out.append({"prompt": f"能告诉我吗：{r['prompt']}", "answer": r["answer"], "tag": "unknown"})
    out = dedupe(out)
    p = ROOT / "ladder_unknown_only.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    (ROOT / "_unknown_only_steps.txt").write_text("300", encoding="utf-8")
    print("unknown-only:", len(out), "rows | steps 300")


if __name__ == "__main__":
    build_balance_tool()
    build_unknown_only()
