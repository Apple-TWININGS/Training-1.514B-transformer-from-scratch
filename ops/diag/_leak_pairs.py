# -*- coding: utf-8 -*-
"""把「被判为泄漏」的几对原文并列打印，判断到底是同题、同类、还是只共享短语。

这决定了「换新题能不能解决」：
  · 同题      -> 换题可以解决
  · 同类      -> 换题无效（能力已被合法训练）；只能换测点或承认
  · 共享短语  -> 假阳性，本来就不算泄漏
"""
import json
import pathlib

detail = json.loads(pathlib.Path("/root/_sft_leak_detail.json").read_text(encoding="utf-8"))
d = json.loads(pathlib.Path("/root/autodl-tmp/sft/pair_v9.json").read_text(encoding="utf-8"))
items = d["sft"]

#: 挑代表性的几条：完全重复、工具模板、事实题、安全题
WANT = ["定金和违约金", "144÷12", "英镑兑人民币", "易燃易爆",
        "微信聊天记录", "地球绕太阳", "省级行政区", "光合作用"]

seen = set()
for x in detail:
    for k in WANT:
        if k in x["q"] and k not in seen:
            seen.add(k)
            it = items[x["sft_idx"]]
            print("=" * 78)
            print("【bench %s %s】重叠 %.0f%%（prompt %.0f%% / answer %.0f%%）· 5-gram %d"
                  % (x["src"].split("/")[0], x["qid"], 100 * x["ratio"],
                     100 * x["r_prompt"], 100 * x["r_answer"], x["ngram"]))
            print("  题面:", x["q"])
            print("\n【SFT #%d · tag=%s】" % (x["sft_idx"], it.get("tag")))
            print("  prompt:", str(it.get("prompt"))[:300].replace("\n", " ⏎ "))
            print("  answer:", str(it.get("answer"))[:400].replace("\n", " ⏎ "))
            print()
