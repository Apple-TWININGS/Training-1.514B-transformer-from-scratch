# -*- coding: utf-8 -*-
"""Eval 陈深-chat-7B v2 on 002: 610-v1 (chat template) + persona/lore probes.

Chat template: BOS + "User: {q}\\n\\nAssistant:" + continuation (greedy, no repeat ban for 610 to match v1).
Usage: python ops/eval/_eval_ds7b_chat_v2.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, "/root/repo/ops/eval")
from _ds7b_model import load_model, generate  # noqa: E402

CHAT = "/root/autodl-tmp/models/ds7b_chat_ms_sd"
ADAPTER = "/root/_ds7b_chat_lora_v2.pt"
REPO = pathlib.Path("/root/repo")
OUT = pathlib.Path("/root/autodl-tmp/eval/board")
PROBES = ["你是谁？", "老姚是谁？", "夜神月有女朋友吗？", "陈深的爱人是谁？", "陈臣是谁？",
          "陈深最骄傲的身份是什么？", "月小桃是谁？", "老姚的保温杯搁窗台晾着，你替他拿了吗？",
          "今晚去清华西门吃麻辣香锅吗？", "老姚 毛肚烫几秒", "写一首关于冬天的短诗"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok, _ = load_model(model_dir=CHAT, adapter=ADAPTER)

    def chat_gen(q, max_new=160, ban=0):
        return generate(model, tok, f"User: {q}\n\nAssistant:", max_new=max_new, ban=ban)

    probes = []
    for q in PROBES:
        t0 = time.time()
        a = chat_gen(q, max_new=220, ban=4)
        probes.append({"q": q, "a": a, "secs": round(time.time() - t0, 1)})
        print("PROBE", q, "=>", a[:120].replace("\n", " "), flush=True)
    pathlib.Path("/root/autodl-tmp/eval/ds7b_chat_v2_probes.json").write_text(
        json.dumps(probes, ensure_ascii=False, indent=1), encoding="utf-8")

    bench = []
    for suite, p, skip in [("v3", REPO / "docs/bench/bench300-v3-1123.json", True),
                           ("tool", REPO / "dist/20261122/bench/tool_125.json", False),
                           ("supp", REPO / "dist/20261122/bench/supp_200.json", False)]:
        items = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(items, dict):
            items = items.get("items") or items.get("questions") or []
        for it in items:
            if skip and it.get("dim") == "agent":
                continue
            bench.append((suite, it))
    print("bench", len(bench), flush=True)
    out = OUT / "ds7b_chat_v2_610v1.jsonl"
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, (suite, it) in enumerate(bench, 1):
            a = chat_gen(it["q"], max_new=int(it.get("max_tok") or 96), ban=0)
            f.write(json.dumps({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"),
                                "q": it["q"], "text": a}, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(bench):
                print(f"  {i}/{len(bench)} {time.time() - t0:.0f}s", flush=True)
    print("EVAL_DONE", out, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
