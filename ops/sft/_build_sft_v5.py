# -*- coding: utf-8 -*-
"""构建 SFT v5（2026-11-18）：砍废话 + 数学配额翻倍 + 新增长链推理

在 v3/v4 那份 189,894 行上做四件事（原始文件不动，只写新文件）：

  ① **砍废话**：去掉客套开头（「好的，」「当然可以」…）与套话中段（「综上所述」「希望对你有帮助」…）；
     去完之后不足 20 字的直接丢；同一句在答案里重复 ≥3 次的（复读模板）也丢。
  ② **配额重排**：novel 3,091 → 1,500（长文续写是「接着往下写」式退化的来源之一）；
     notes 保留（技术笔记有用）。
  ③ **数学扩容**：并入 `_gen_reasoning_v5.py` 的 math_chain（多步应用题，答案独立末行）。
  ④ **补长链逻辑**：并入 logic_order / logic_word / logic_entail / logic_chain / logic_syllog / logic_bool，
     全部「结论先说 + 答案独立末行」，专门针对 610 推理维的三类失败（数值没算、极性答反、格式崩坏）。

用法：
  python ops/sft/_build_sft_v5.py --dry-run
  python ops/sft/_build_sft_v5.py --apply
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re

SRC = "/root/autodl-tmp/sft/v3_195k.jsonl"
GEN = "/root/autodl-tmp/sft/gen_reasoning_v5.jsonl"
EXTRA_DIR = "/root/autodl-tmp/sft/api_extra"
#: 002 上造完但没进过 1.5B 训练的 API 数据（2026-11-18 扫出，重判重叠率见 docs）
EXTRAS = ["cot_zh", "math_phys_cs", "cs408", "code_bank300", "code_textbook",
          "danger_refuse2", "english_vocab", "english_grammar", "english_qa"]
#: 生成数据只取这么多（真实 API 数据顶上来了，合成数据退到只教格式）
SYNTH_MATH, SYNTH_LOGIC = 6000, 2000
OUT = "/root/autodl-tmp/sft/v5_200k.jsonl"
MANIFEST = "/root/autodl-tmp/sft/sft_v5_manifest.json"

CLEAN_CAP = {"novel": 1500, "know": 30000}
GREET = re.compile(r"^\s*(好的|好|当然|当然可以|没问题|可以|明白|收到|很高兴(为你|为您)?(解答|回答)|"
                   r"很乐意(为你|为您)?(解答|回答)|这是一个很好的问题)[，,。:：!！\s]*")
FLUFF_MID = ["希望对你有帮助", "希望以上内容", "综上所述，", "总的来说，", "总而言之，",
             "需要注意的是，", "值得一提的是，", "如果你想了解更多", "如有其他问题",
             "首先，我们需要明确", "让我们一起来"]
SPLIT = re.compile(r"[。！？\n]+")
#: 代码/工具 JSON 里重复行是语法结构，不能当复读删掉
SKIP_REPEAT = {"code_exec", "tool_json", "tool"}


def load(path: str) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if isinstance(r, dict) and "sft" in r:
            rows.extend(r["sft"])
        else:
            rows.append(r)
    return rows


def repeats(a: str) -> bool:
    """句子级复读：同一句（≥25 字）出现 ≥3 次才算；短句/代码行不算。"""
    sents = [s.strip() for s in SPLIT.split(a) if len(s.strip()) >= 25]
    if not sents:
        return False
    c = collections.Counter(sents)
    return c.most_common(1)[0][1] >= 3


def clean(row: dict) -> tuple[dict, str]:
    """返回 (新行, 处理标记)；标记：ok / greet / fluff / short / repeat"""
    a = str(row.get("answer", ""))
    mark = "ok"
    a2 = GREET.sub("", a)
    if a2 != a:
        mark = "greet"
    if any(w in a2 for w in FLUFF_MID):
        for w in FLUFF_MID:
            a2 = a2.replace(w, "")
        mark = "fluff"
    if len(a2.strip()) < 20:
        return row, "short"
    if row.get("tag") not in SKIP_REPEAT and repeats(a2):
        return row, "repeat"
    r = dict(row)
    r["answer"] = a2.strip()
    return r, mark


def key_of(r: dict) -> str:
    s = (str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode("utf-8")
    return hashlib.sha1(s).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261118)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    base = load(SRC)
    gen = load(GEN)
    print(f"输入：base {len(base):,} · 生成的推理/数学 {len(gen):,}")

    marks = collections.Counter()
    kept = []
    for r in base:
        r2, m = clean(r)
        marks[m] += 1
        if m in ("short", "repeat"):
            continue
        kept.append(r2)
    print(f"① 砍废话：{len(base):,} → {len(kept):,}  明细 {dict(marks)}")

    #: ② per-tag 限额
    by_tag = collections.defaultdict(list)
    for r in kept:
        by_tag[r.get("tag", "?")].append(r)
    out = []
    for tag, rs in by_tag.items():
        cap = CLEAN_CAP.get(tag)
        if cap and len(rs) > cap:
            out.extend(rnd.sample(rs, cap))
            print(f"② {tag}: {len(rs):,} → {cap:,}（限额）")
        else:
            out.append(rs) if False else out.extend(rs)

    #: ③ 并入真实 API 数据（题面已存在于 base 的跳过）
    base_prompts = {str(r.get("prompt", "")) for r in out}
    added_api = collections.Counter()
    import os
    for name in EXTRAS:
        path = os.path.join(EXTRA_DIR, f"{name}.jsonl")
        if not os.path.isfile(path):
            print(f"③ 跳过 {name}（缺文件）")
            continue
        rows = load(path)
        n0 = 0
        for r in rows:
            q = str(r.get("prompt", ""))
            if not q or q in base_prompts:
                continue
            base_prompts.add(q)
            r2 = dict(r)
            r2.setdefault("tag", name)
            out.append(r2)
            n0 += 1
        added_api[name] = n0
        print(f"③ {name:16s} +{n0:6,d}（源 {len(rows):,}）")

    #: ④ 并入生成数据（数学/逻辑各取固定量，避免合成数据喧宾夺主）
    gen_by_tag = collections.defaultdict(list)
    for r in gen:
        gen_by_tag[r.get("tag", "?")].append(r)
    pick = rnd.sample(gen_by_tag["math_chain"], min(SYNTH_MATH, len(gen_by_tag["math_chain"])))
    rest = SYNTH_LOGIC
    for tag in ("logic_entail", "logic_bool", "logic_chain", "logic_syllog"):
        pick.extend(gen_by_tag.get(tag, []))
        rest -= len(gen_by_tag.get(tag, []))
    pool = gen_by_tag.get("logic_order", []) + gen_by_tag.get("logic_word", [])
    if rest > 0 and pool:
        pick.extend(rnd.sample(pool, min(rest, len(pool))))
    added = 0
    for r in pick:
        q = str(r.get("prompt", ""))
        if q in base_prompts:
            continue
        base_prompts.add(q)
        out.append(r)
        added += 1
    print(f"④ 生成数据 +{added:,}（math {min(SYNTH_MATH, len(gen_by_tag['math_chain'])):,} · logic {added - min(SYNTH_MATH, len(gen_by_tag['math_chain'])):,}）")

    rnd.shuffle(out)
    tags = collections.Counter(r.get("tag", "?") for r in out)
    lens = sorted(len(str(r.get("answer", ""))) for r in out)
    mathish = sum(1 for r in out if r.get("tag") in ("math_chain", "arith", "know"))
    print(f"\n总计 {len(out):,} 条 · 答案 p50={lens[len(lens)//2]} p90={lens[int(len(lens)*0.9)]}")
    print("tag 分布：")
    for t, c in tags.most_common():
        print(f"  {t:16s} {c:7,d}  {100*c/len(out):5.1f}%")
    print(f"数学相关（arith+math_chain+know）{mathish:,} = {100*mathish/len(out):.1f}%")

    if not a.apply:
        print("\n（dry-run：未写文件）")
        return
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"total": len(out), "tags": dict(tags), "marks": dict(marks),
               "added_generated": added, "caps": CLEAN_CAP,
               "answer_len_p50": lens[len(lens) // 2], "answer_len_p90": lens[int(len(lens) * 0.9)]},
              open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n写出 {OUT}（{len(out):,} 条）· manifest {MANIFEST}")


if __name__ == "__main__":
    main()
