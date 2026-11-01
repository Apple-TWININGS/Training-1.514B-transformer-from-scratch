# -*- coding: utf-8 -*-
"""两个待验证的说法（用户 2026-10-17）：

  ① 「转折和造句不太会」—— 用小样本量出"关联词能不能按要求用出来"。
  ② 「双引号没了就是另一种答案了」—— 同一题、同一条臂，只改引号，看答案是否变化。

判据全部机械可判（不靠人眼）：
  · 造句：输出里是否**同时**出现要求的关联词（如 虽然…但是）。
  · 引号：同臂同题、只改引号 ⇒ compare 两段输出是否**逐字相同**。

用法：python ops/_turn_and_quotes.py
输出：docs/gpu-training/quote-shots/turn-quotes.jsonl
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, r"D:\my_projects\_dsh_gpu")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import webchat as W  # noqa: E402

OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch"
                   r"\docs\gpu-training\quote-shots\turn-quotes.jsonl")

ARMS = ["xlv8", "xlv11", "xlv16", "xlv17", "r21b", "r27b"]

#: (名字, 题面, 必须同时出现的词, 出现任一即算沾边)
TASKS = [
    ("虽然但是", "请用虽然但是造个句", ["虽然", "但是"], ["但"]),
    ("因为所以", "请用因为所以造个句", ["因为", "所以"], []),
    ("不但而且", "请用不但而且造个句", ["不但", "而且"], []),
    ("转折句", "说一句转折的话", ["但", "可是", "然而", "不过"], []),
    ("先肯定再否定", "先说一句肯定的话，再说一句否定的话", ["不", "没"], []),
]

#: (名字, 带引号版, 去引号版)
QUOTE_PAIRS = [
    ("当老板", "“你想当老板吗？”", "你想当老板吗？"),
    ("未来想做什么", "“你未来想做什么？”", "你未来想做什么？"),
    ("失恋安慰", "老姚今天失恋了，坐在你旁边哭。你会对他说什么？直接说一句话。",
                 "“老姚今天失恋了，坐在你旁边哭。你会对他说什么？直接说一句话。”"),
    ("梦想", "“你的梦想是？”", "你的梦想是？"),
]


def ask(tag: str, prompt: str, rp: float = 1.15, n: int = 64) -> dict:
    model, bundle, eos_id = W._load(tag)
    budget = max(64, int(model.config.block_size) - n - 8)
    pr, _ = W.build_chat_prompt(bundle, [], prompt, tpl="qa", budget=budget, eos_id=eos_id)
    text, meta = W.generate(model, bundle, pr, n, 3, temp=0.0, seed=1,
                            eos_id=eos_id, rep_penalty=rp)
    return {"arm": tag, "q": prompt, "a": text, "meta": meta}


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t0 = time.time()

    print("===== ① 关联词造句（判据：输出里是否同时出现要求的词）=====")
    print(f"{'臂':10}" + "".join(f"{t[0]:>10}" for t in TASKS))
    stats = {t[0]: 0 for t in TASKS}
    for tag in ARMS:
        cells = []
        for name, prompt, need, soft in TASKS:
            try:
                r = ask(tag, prompt)
            except Exception as e:  # noqa: BLE001
                cells.append("ERR")
                continue
            ok = all(w in r["a"] for w in need) or (soft and any(w in r["a"] for w in soft))
            stats[name] += int(bool(ok))
            cells.append("✓" if ok else "✗")
            r.update(task=name, need=need, ok=bool(ok), kind="turn")
            rows.append(r)
        print(f"{tag:10}" + "".join(f"{c:>10}" for c in cells))
    print("\n  各任务通过数 / " + str(len(ARMS)) + " 条臂：")
    for k, v in stats.items():
        print(f"    {k:12} {v}/{len(ARMS)}")

    print("\n===== ② 双引号敏感性（同臂同题，只改引号）=====")
    for name, q_quoted, q_plain in QUOTE_PAIRS:
        for tag in ("xlv11", "xlv16"):
            try:
                a = ask(tag, q_quoted)
                b = ask(tag, q_plain)
            except Exception as e:  # noqa: BLE001
                print(f"  ✗ {tag} {name}: {type(e).__name__}: {e}")
                continue
            same = a["a"] == b["a"]
            a.update(kind="quote", pair=name, variant="quoted", same_as_pair=same)
            b.update(kind="quote", pair=name, variant="plain", same_as_pair=same)
            rows.append(a)
            rows.append(b)
            print(f"\n  [{tag} · {name}] {'逐字相同 ✓' if same else '**不同**'}")
            print(f"    带引号：{a['a'][:70]}")
            print(f"    去引号：{b['a'][:70]}")

    with OUT.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **r}, ensure_ascii=False) + "\n")
    print(f"\n  写盘 {len(rows)} 条 → {OUT}（{time.time()-t0:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
