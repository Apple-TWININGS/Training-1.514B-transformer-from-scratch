# -*- coding: utf-8 -*-
"""造「小说版」：续写样本为主 + 通用回放（防止只会续写、不会答问题）。

配比：小说 545 条（60%）+ 回放 360 条（40%）
  回放分配：法律 80 / 数学 80 / 百科 100 / 医疗 40 / 工具 60

输出 /root/autodl-tmp/sft/pair_novel_v1.json
"""
import json
import pathlib
import random
from collections import defaultdict

BASE = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
NOVEL = pathlib.Path("/root/autodl-tmp/sft/novel_cont_docx.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_novel_v1.json")

REPLAY = {
    "law_qa": 80,
    "cot_math": 80,
    "百科": 100,      #: 从多个 baike_* 标签合取
    "medical": 40,
    "工具": 60,       #: 从多个 tool_* 标签合取
}
BAIKE = ["kb_baike", "baike_生物", "baike_计算机", "baike_政治", "baike_地理",
         "baike_教育", "baike_生活", "baike_美术", "baike_语文", "baike_数学",
         "baike_历史", "baike_化学", "baike_物理"]
TOOL = ["tool_call", "tool_multi", "tool_hard", "tool_seed",
        "tool_fail", "tool_clarify", "tool_chain", "tool_parallel"]

rng = random.Random(20261109)


def sample(xs, n):
    return xs if len(xs) <= n else rng.sample(xs, n)


def main():
    novel = [json.loads(l) for l in NOVEL.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("小说续写 %d 条" % len(novel), flush=True)

    d = json.loads(BASE.read_text(encoding="utf-8"))
    it = d["sft"] if isinstance(d, dict) else d
    by = defaultdict(list)
    for x in it:
        by[x.get("tag", "?")].append(x)

    pool = {
        "law_qa": by.get("law_qa", []),
        "cot_math": by.get("cot_math", []),
        "百科": [x for t in BAIKE for x in by.get(t, [])],
        "medical": by.get("medical", []),
        "工具": [x for t in TOOL for x in by.get(t, [])],
    }
    rep = []
    for k, n in REPLAY.items():
        take = sample(pool[k], min(n, len(pool[k])))
        rep.extend(take)
        print("  回放 %-8s 取 %3d / 可用 %6d%s"
              % (k, len(take), len(pool[k]), "  ⚠️ 不足" if len(take) < n else ""), flush=True)

    mixed = novel + rep
    rng.shuffle(mixed)
    OUT.write_text(json.dumps({"sft": mixed}, ensure_ascii=False), encoding="utf-8")
    tot = len(mixed)
    print("\n=== 小说版配比 ===")
    print("  小说续写 %4d 条（%.1f%%）" % (len(novel), 100 * len(novel) / tot))
    print("  通用回放 %4d 条（%.1f%%）" % (len(rep), 100 * len(rep) / tot))
    print("  合计     %4d 条" % tot)
    print("建议 2-3 epoch（滑窗来自 13 份作品，再多会背场景）")
    print("写出 %s" % OUT)


if __name__ == "__main__":
    main()
