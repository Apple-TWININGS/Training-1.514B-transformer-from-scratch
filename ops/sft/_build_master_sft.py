#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把散在各处的 SFT 数据合成一份 master 集（带来源标签，方便按比例抽样）。

现状（2026-10-31）
------------------
| 来源 | 文件 | 条数 |
|---|---|---|
| 人设（你改过的 33 条） | shen_persona.jsonl | 33 |
| 知识（递归/光芯片，用 short 版） | shen_knowledge.jsonl | 2 |
| LeetCode 全量 | leetcode.jsonl | 4428 |
| 故障排查（合成） | tech_debug_1500.jsonl | 1500 |
| 学堂在线笔记/问答 | notes_kb.jsonl | 1612 |
| 对抗样本（**只评测**） | shen_adv.jsonl | 8 |

产物
----
    docs/sft/master_sft.jsonl   每行 {prompt, answer, source, tag}
    docs/sft/master_sft.md      统计（按来源/长度/关键词）
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

D = pathlib.Path("docs/sft")
OUT = D / "master_sft.jsonl"
REPORT = D / "master_sft.md"

SOURCES = [
    ("shen_persona.jsonl", "persona", "人设（用户逐条改过）"),
    ("shen_knowledge.jsonl", "knowledge", "知识（百科摘抄→简化为小模型口吻）"),
    ("leetcode.jsonl", "code", "LeetCode 全量题库"),
    ("tech_debug_1500.jsonl", "debug", "故障排查（CPU/GPU/网络/安全/大模型工程）"),
    ("notes_kb.jsonl", "notes", "学堂在线课程笔记/面试问答"),
    #: ⚠️ 2026-10-31 补：用户问「persona 里那些陈深的故事没了吗」——确实漏了。
    #: `n336_s16.json` 就是人设故事集（「谁给你煮过泡面」→ 夜神月是我室友…），
    #: `identity_qa*` 是身份问答。它们不在我新造的文件里，而在早先几轮的配方里。
    ("n336_s16.json", "persona_story", "陈深人设故事（336M 第十六轮）"),
    ("identity_qa.jsonl", "persona_identity", "身份问答 v1"),
    ("identity_qa_v2.jsonl", "persona_identity", "身份问答 v2"),
    ("identity_qa_v3.jsonl", "persona_identity", "身份问答 v3"),
    ("s11_creative_eq.jsonl", "creative", "情绪/创作（S11）"),
    ("round9_gen.jsonl", "tool", "工具调用 / JSON 输出（R9）"),
]
#: 同一题面只留一条（人设集之间重叠很多：identity_qa 与 n336_s16 就有大量同题）
DEDUPE_TAGS = ("persona", "persona_story", "persona_identity", "persona_life")

#: 第二轮补充扫描：老几轮的「配方文件」里混着大量陈深生活向的样本
#: （北京小吃/烤鸭毛肚/清华紫荆/海淀/地理）。用户 2026-10-31 点名要这些，
#: 与其把它们留在几百 MB 的混合包里，不如按关键词提出来单独打标签。
EXTRA_SCAN = ["n336_s2.json", "n336_s5.json", "n336_s14.json", "n336_s17.json",
              "lesson9_safe.json", "s11_creative_eq.jsonl", "round9_gen.jsonl"]
LIFE_KW = re.compile(r"陈深|夜神月|烤鸭|毛肚|豆汁|卤煮|小吃|清华|紫荆|海淀|北京|地理|熬夜|火锅|食堂")


def scan_life(d: pathlib.Path, seen: set[str]) -> list[dict]:
    out = []
    for fn in EXTRA_SCAN:
        p = d / fn
        if not p.is_file():
            continue
        for r in load_rows(p):
            pr = r.get("prompt") or ""
            a = r.get("answer") or ""
            if not pr or not a or len(a) < 3:
                continue
            if not (LIFE_KW.search(pr) or LIFE_KW.search(a)):
                continue
            key = "".join(pr.split())
            if key in seen:
                continue
            seen.add(key)
            out.append({"prompt": pr, "answer": a, "source": fn, "tag": "persona_life"})
    return out


def load_rows(p: pathlib.Path) -> list[dict]:
    """支持 .jsonl 与 `{"sft": [...]}` 两种格式。"""
    if p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        arr = obj.get("sft") if isinstance(obj, dict) else obj
        return arr or []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    rows, stats = [], {}
    seen_persona: set[str] = set()
    for fn, tag, desc in SOURCES:
        p = D / fn
        if not p.is_file():
            print(f"  跳过 {fn}（不存在）")
            continue
        n = 0
        for r in load_rows(p):
            a = r.get("answer_short") or r.get("answer") or r.get("answer_long") or ""
            if isinstance(a, dict):              # knowledge 集有 answer_long/answer_short
                a = r.get("answer_short") or a.get("answer_short") or ""
            prompt = r.get("prompt") or ""
            if not a or not prompt:
                continue
            #: 人设类之间重叠很多：按「去空白后的题面」去重，先到先得（顺序即优先级）
            if tag in DEDUPE_TAGS:
                key = "".join(prompt.split())
                if key in seen_persona:
                    continue
                seen_persona.add(key)
            rows.append({"prompt": prompt, "answer": a, "source": fn, "tag": tag})
            n += 1
        stats[fn] = {"n": n, "tag": tag, "desc": desc, "file": fn}

    #: 第二轮：从老配方里把「生活向」样本提出来（北京小吃/烤鸭毛肚/清华紫荆/地理）
    life = scan_life(D, seen_persona)
    rows.extend(life)
    stats["+".join(EXTRA_SCAN)] = {"n": len(life), "tag": "persona_life",
                                   "desc": "生活向（小吃/烤鸭/毛肚/清华/地理）从老配方提取",
                                   "file": "+".join(EXTRA_SCAN)}

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_tag = collections.Counter(r["tag"] for r in rows)
    L = [len(r["answer"]) for r in rows]
    lines = ["# SFT master 集（2026-10-31）", "",
             f"共 **{len(rows)}** 条 → `{OUT.name}`", "",
             "| tag | 来源 | 条数 |", "|---|---|---|"]
    for fn, meta in stats.items():
        lines.append(f"| {meta['tag']} | {meta['desc']} | {meta['n']:,} |")
    lines += ["", f"答案长度 min {min(L)} · 中位 {sorted(L)[len(L)//2]} · max {max(L)} 字",
              "", "## 按 tag 分布", "", "| tag | 条数 | 占比 |", "|---|---|---|"]
    for t, n in by_tag.most_common():
        lines.append(f"| {t} | {n:,} | {n / len(rows):.1%} |")
    lines += ["",
              "> 对抗样本（`shen_adv.jsonl` 8 条）**没有并进来**——只做评测，不进训练。",
              "> 人设只有 33 条：混训时建议占比 3–8%，靠重复采样，别靠文件条数。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(rows):,} 条 → {OUT}")
    for t, n in by_tag.most_common():
        print(f"  {t:<10}{n:>6,}  ({n / len(rows):.1%})")
    print(f"  答案长度 中位 {sorted(L)[len(L)//2]} · max {max(L)}")
    print(f"  报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
