# -*- coding: utf-8 -*-
"""从通用 SFT 里造「代码版」：代码为主 + 通用能力回放（防灾难性遗忘）。

为什么不能只训代码子集：
  纯代码 SFT 会让模型忘掉指令跟随、中文表达、拒答边界——这叫灾难性遗忘。
  标准做法是掺「回放数据」(replay)，比例 20-35%。

配比（目标）：
  代码        约 17,976 条（现有 15,976 + 新补约 2,000）—— 约 70%
  通用回放     约 7,700 条 —— 约 30%
    法律        1,500（用户明确在意）
    数学        2,000
    百科        2,000（中文表达与常识）
    医疗          800
    工具调用    1,000（与代码相邻的能力）
    制度/工艺     400（保持工业语感）

输出 /root/autodl-tmp/sft/pair_code_v1.json
"""
import json
import pathlib
import random
from collections import Counter, defaultdict

BASE = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
GAPS = pathlib.Path("/root/autodl-tmp/sft/code_gaps.jsonl")   #: 可能不存在/不完整
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_code_v1.json")

CODE_TAGS = ("code_impl", "code", "code_zh", "debug")
NEW_TAGS = ("code_ml", "code_explain", "code_refactor", "code_algo")
REPLAY = {
    "law_qa": 1500, "cot_math": 2000,
    "kb_baike": 700,
    "baike_生物": 150, "baike_计算机": 200, "baike_政治": 120, "baike_地理": 110,
    "baike_教育": 100, "baike_生活": 100, "baike_美术": 100, "baike_数学": 100,
    "baike_语文": 100, "baike_历史": 80, "baike_化学": 50, "baike_物理": 60,
    "medical": 800,
    "tool_call": 400, "tool_multi": 150, "tool_hard": 150,
    "tool_fail": 130, "tool_clarify": 120, "tool_chain": 191, "tool_parallel": 81,
    "internal": 100, "internal_v2": 300,
}
rng = random.Random(20261108)


def sample(xs, n):
    if len(xs) <= n:
        return xs
    return rng.sample(xs, n)


def main():
    d = json.loads(BASE.read_text(encoding="utf-8"))
    it = d["sft"] if isinstance(d, dict) else d
    by = defaultdict(list)
    for x in it:
        by[x.get("tag", "?")].append(x)

    code = []
    for t in CODE_TAGS:
        code.extend(by.get(t, []))
    print("现有代码 %d 条" % len(code), flush=True)

    gaps = []
    if GAPS.is_file():
        gaps = [json.loads(l) for l in GAPS.read_text(encoding="utf-8").splitlines() if l.strip()]
        print("新补代码 %d 条（%s）" % (len(gaps), dict(Counter(g["tag"] for g in gaps))),
              flush=True)
    else:
        print("⚠️ 没有新补代码文件，只用语料里现有的", flush=True)

    out = code + gaps
    cnt = Counter(x.get("tag") for x in out)
    print("代码合计 %d：%s" % (len(out), dict(cnt)), flush=True)

    #: 回放
    rep = []
    for tag, n in REPLAY.items():
        pool = by.get(tag, [])
        take = sample(pool, min(n, len(pool)))
        rep.extend(take)
        print("  回放 %-14s 取 %4d / 可用 %5d%s"
              % (tag, len(take), len(pool), "  ⚠️ 不足" if len(take) < n else ""), flush=True)
    print("回放合计 %d" % len(rep), flush=True)

    mixed = out + rep
    rng.shuffle(mixed)
    OUT.write_text(json.dumps({"sft": mixed}, ensure_ascii=False), encoding="utf-8")
    tot = len(mixed)
    print("\n=== 代码版配比 ===")
    print("  代码 %6d 条（%.1f%%）" % (len(out), 100 * len(out) / tot))
    print("  回放 %6d 条（%.1f%%）" % (len(rep), 100 * len(rep) / tot))
    print("  合计 %6d 条" % tot)
    print("写出 %s" % OUT)


if __name__ == "__main__":
    main()
