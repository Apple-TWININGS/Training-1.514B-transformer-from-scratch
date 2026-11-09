# -*- coding: utf-8 -*-
"""代码版 v2 配比：**保留全部知识域**，只把代码加码 3×（用户 2026-11-08 意见）。

v1 的问题（用户指出）：
  代码 66.4% + 回放 33.6% -> 代码版会比工业版**弱很多**：
  百科从 75,300 掉到 1,920、心理学 1,498 只剩 0、医疗 60,000 掉到 800。
  但代码助手日常也要答「什么是 B+树」「方差和偏差的区别」「心理学里的禀赋效应」。

v2 原则：
  1) **不砍域**：每个 tag 都保留，小 tag（<5,000 条）**全留**，不按比例腰斩
  2) 大 tag（法律/数学/医疗/百科）按比例降采，总量压到 163k（SFT 过 20 万条边际收益递减）
  3) 代码加码 **3×**（重复采样），让代码的梯度份额从 2.7% 提到 ~21%
  4) 工具调用、制度/工艺、心理学全留

预期：总约 25 万，代码 21%，法律 26%，数学 22%，百科 9%，医疗 7%，
      心理学 1,498、工具 1,942、制度 445 全部保留。
"""
import json
import pathlib
import random
from collections import Counter, defaultdict

BASE = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
GAPS = pathlib.Path("/root/autodl-tmp/sft/code_gaps.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_code_v2.json")

CODE_TAGS = ("code_impl", "code", "code_zh", "debug")
NEW_CODE_TAGS = ("code_ml", "code_explain", "code_refactor", "code_algo")
BIG = {"law_qa": 212738, "cot_math": 182691, "medical": 59999}   #: 百科按 tag 逐个算
BIG_BUDGET = 163_000        #: 大 tag 降采后的总量预算
CODE_MULT = 3               #: 代码重复采样倍数
SMALL_KEEP = 5000           #: 小于这个数的 tag 全留

rng = random.Random(20261112)


def main():
    d = json.loads(BASE.read_text(encoding="utf-8"))
    it = d["sft"] if isinstance(d, dict) else d
    by = defaultdict(list)
    for x in it:
        by[x.get("tag", "?")].append(x)

    #: ── 1. 代码块（现有 + 新补），3× 过采样 ──
    code_u = []
    for t in CODE_TAGS:
        code_u.extend(by.get(t, []))
    if GAPS.is_file():
        gaps = [json.loads(l) for l in GAPS.read_text(encoding="utf-8").splitlines() if l.strip()]
        gaps = [g for g in gaps if g.get("tag") in NEW_CODE_TAGS]
        code_u.extend(gaps)
        print("新补代码 %d 条" % len(gaps), flush=True)
    code = []
    for _ in range(CODE_MULT):
        code.extend(code_u)
    print("代码唯一 %d · 3× -> %d" % (len(code_u), len(code)), flush=True)

    #: ── 2. 通用块：小 tag 全留，大 tag 按比例降采 ──
    big_tags = [t for t in by if t not in CODE_TAGS and len(by[t]) >= SMALL_KEEP]
    small_tags = [t for t in by if t not in CODE_TAGS and len(by[t]) < SMALL_KEEP]
    small_n = sum(len(by[t]) for t in small_tags)
    budget = BIG_BUDGET - 0                       #: 大 tag 预算
    big_total = sum(len(by[t]) for t in big_tags)
    factor = min(1.0, budget / max(1, big_total))
    print("小 tag %d 个全留 %d 条 · 大 tag %d 个（原 %d）降采 %.3f"
          % (len(small_tags), small_n, len(big_tags), big_total, factor), flush=True)

    general = []
    for t in small_tags:
        general.extend(by[t])
    for t in big_tags:
        pool = by[t]
        n = int(len(pool) * factor)
        general.extend(pool if n >= len(pool) else rng.sample(pool, n))

    mixed = code + general
    rng.shuffle(mixed)
    OUT.write_text(json.dumps({"sft": mixed}, ensure_ascii=False), encoding="utf-8")

    tot = len(mixed)
    c = Counter(x.get("tag") for x in mixed)
    print("\n=== 代码版 v2 ===")
    print("总计 %d 条（代码 %d = %.1f%% · 通用 %d = %.1f%%）"
          % (tot, len(code), 100 * len(code) / tot, len(general), 100 * len(general) / tot))
    print("\n关键域占比：")
    for name, tags in (
            ("代码", CODE_TAGS + NEW_CODE_TAGS),
            ("法律 law_qa", ("law_qa",)),
            ("数学 cot_math", ("cot_math",)),
            ("医疗", ("medical",)),
            ("百科(13类)", tuple(t for t in c if t.startswith("baike_") or t == "kb_baike")),
            ("心理学 kb_psy", ("kb_psy",)),
            ("工具调用", tuple(t for t in c if t.startswith("tool_"))),
            ("制度/工艺", ("internal", "internal_v2")),
            ("k12", ("k12",)),
            ("法典原文", ("id_regs",)),
    ):
        n = sum(c.get(t, 0) for t in tags)
        print("  %-16s %7d  %5.2f%%" % (name, n, 100 * n / tot))
    print("\n写出 %s" % OUT)


if __name__ == "__main__":
    main()
