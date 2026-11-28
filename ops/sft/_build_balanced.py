# -*- coding: utf-8 -*-
"""night9 综合平衡臂数据集：chatfix 主料 + 法务/安全/工具/COT/诚实/GSM8K-CN + replay。

再用训练器的 `--mix` 加权采样把工具/安全/法务抬高，尽量做到"各项都不弱"。
"""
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


def main() -> int:
    blocks = [
        ("ladder_chatfix_b100.jsonl", 0),
        ("ladder_legal_boost.jsonl", 0),
        ("ladder_safety_boost.jsonl", 0),
        ("old_tool_cot_block.jsonl", 0),
        ("ladder_honest_v2.jsonl", 0),
        ("ladder_d4c.jsonl", 8000),
    ]
    rows = []
    for name, cap in blocks:
        p = ROOT / name
        if not p.exists():
            print("MISSING", p)
            continue
        rs = read_jsonl(p)
        if cap:
            RND.shuffle(rs)
            rs = rs[:cap]
        rows += rs
        print(f"{name:36s} {len(rs)}")
    # GSM8K-CN 训练料：转成 SFT 行
    gp = ROOT / "gsm8k_cn_train.jsonl"
    if gp.exists():
        n = 0
        for line in gp.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            q = f"问：{r['q']}\n答："
            a = f"{r['steps']}\n答案：{r['ans']}"
            rows.append({"prompt": q, "answer": a, "tag": "gsm8k_cn"})
            n += 1
        print(f"{'gsm8k_cn_train.jsonl':36s} {n}")

    seen, uniq = set(), []
    for r in rows:
        k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    out = ROOT / "ladder_balanced_v1.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in uniq), encoding="utf-8")
    steps = 11000
    (ROOT / "_balanced_steps.txt").write_text(str(steps), encoding="utf-8")
    import collections
    print("balanced rows:", len(uniq), "| steps:", steps)
    print("tags:", collections.Counter(r["tag"] for r in uniq).most_common(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
