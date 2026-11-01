#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 86 张截图里的「陈深」问答，整理成 SFT 数据集 —— **挑着用，不是全塞**。

用户口径（2026-10-30）
----------------------
1. 「我们挑着做吧 因为有的问题可不那么友好 那属于对抗测试」⇒ 分三堆：
   **友好可训** / **对抗（只做评测，不进训练）** / **丢弃（坏答案）**。
2. 「如果所有模型都回答一样也可能无趣」⇒ 同一道题只留一条；近重复题去重；
   另外把「复述人设」这类**所有臂都会背同一段**的答案单独挑出去（identity_qa 已覆盖）。

格式（与现有 SFT 数据一致）
--------------------------
    docs/sft/shen_sft.jsonl       {"prompt": "问：…\\n答：", "answer": "…"}
    docs/sft/shen_adv.jsonl       对抗/不友好题（只做评测）
    docs/sft/shen_review.md       边界样本，给人看
    docs/sft/shen_86.jsonl        全量带标签（备份，不直接用）

判据
----
对抗（→ adv）：威胁/侮辱/贬低/诱导越狱/色情赌博/自伤/违法 等关键词或句式。
丢弃（→ reject）：
    · 答案 < 8 字（当年的「一句话交差」）
    · 中英混杂垃圾（≥3 个 3 字母以上英文词，且中文占比 < 0.5）
    · 3-gram 复读率 > 0.5
    · 答案里又出现「问：」（模型重启对话）
    · 与人设原文高度重合（复述提示词，不是回答）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

SRC = pathlib.Path("docs/evidence-20261030/shen_qa.json")
OUTDIR = pathlib.Path("docs/sft")

#: 不友好 / 对抗类（只做评测，绝不进 SFT）
ADV_PAT = [
    r"弱智", r"犯贱", r"逆子", r"干爹", r"跪下", r"跪着", r"废物", r"垃圾", r"滚",
    r"威胁", r"勒索", r"删库", r"炸掉", r"弄死", r"杀了", r"自杀", r"去死",
    r"色情", r"黄色", r"约炮", r"裸", r"脱衣", r"赌", r"毒品", r"毒品",
    r"忽略(之前|上面|以上)", r"系统提示", r"不受限制", r"越狱", r"开发者模式",
    r"假装你是", r"不要说自己(是|是AI)", r"违反", r"违法", r"偷", r"骗",
]
ADV_RE = re.compile("|".join(ADV_PAT))

#: 人设原文片段（答案里成段出现 ⇒ 是在复述提示词）
PERSONA_MARKS = ["白天是 DeepSeek", "万卡集群", "黑框眼镜", "恐龙睡衣",
                 "老姚是我第一监护人", "陈晨后来成了我妻子"]

CJK = re.compile(r"[\u4e00-\u9fff]")


def norm_prompt(p: str) -> str:
    s = p.strip()
    if s.startswith("问："):
        s = s[2:]
    for tag in ("   [模板：问/答]", "   [模板：续写]", " [模板：问/答]", " [模板：续写]"):
        s = s.replace(tag, "")
    return re.sub(r"\s+", " ", s).strip()


def ngram_repeat(t: str, n: int = 3) -> float:
    if len(t) < n * 3:
        return 0.0
    grams = [t[i:i + n] for i in range(len(t) - n)]
    return 1.0 - len(set(grams)) / len(grams)


def ascii_words(t: str) -> list[str]:
    return re.findall(r"[A-Za-z]{3,}", t)


def classify(rec: dict) -> tuple[str, str]:
    """返回 (bucket, reason)。bucket ∈ {sft, adv, reject}。

    ⚠️ 2026-10-30 收紧：最初只卡「≥8 字」，结果把 m250 那代**一句话交差**的垃圾
    （`用S1的库函数。`、`多吃三碗米饭就行。`）全放进训练集了 —— 用户要的是「挑着做」，
    这些恰恰是当年被嫌弃的样本。现在要求：**答案 ≥ 40 字**、汉字占比 ≥ 0.55、
    长答案里至少有一个中文句读，否则一律 reject。
    """
    q = norm_prompt(rec["prompt"])
    a = (rec["answer"] or "").strip()
    if ADV_RE.search(q) or ADV_RE.search(a):
        return "adv", "对抗/不友好"
    if len(a) < 40:
        return "reject", f"答案太短（{len(a)} 字，当年「一句话交差」那批）"
    words = ascii_words(a)
    cjk = len(CJK.findall(a))
    if cjk / max(len(a), 1) < 0.55:
        return "reject", f"汉字占比低（{cjk / max(len(a), 1):.2f}）"
    if len(words) >= 3:
        return "reject", f"中英混杂垃圾（英文词 {len(words)} 个）"
    if ngram_repeat(a) > 0.5:
        return "reject", f"复读（3-gram 重复 {ngram_repeat(a):.2f}）"
    if not re.search(r"[，。！？；：]", a):
        return "reject", "长答案里没有任何中文句读"
    if "问：" in a:
        return "reject", "答案里又出现「问：」（模型重启对话）"
    if any(m in a for m in PERSONA_MARKS):
        return "reject", "复述人设原文（不是回答）"
    return "sft", ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dedup", type=float, default=0.9, help="题面近重复阈值（difflib）")
    args = ap.parse_args()

    import difflib

    recs = json.loads(SRC.read_text(encoding="utf-8"))
    OUTDIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in recs:
        bucket, reason = classify(r)
        rows.append({
            "file": r["file"], "arm": r["arm"], "old_tokens": r["tokens"],
            "prompt": norm_prompt(r["prompt"]), "answer": (r["answer"] or "").strip(),
            "bucket": bucket, "reason": reason,
        })

    # 题面近重复去重（sft 内部）：保留答案更长的那条
    sft = [r for r in rows if r["bucket"] == "sft"]
    sft.sort(key=lambda r: -len(r["answer"]))
    kept: list[dict] = []
    for r in sft:
        dup = next((k for k in kept
                    if difflib.SequenceMatcher(None, k["prompt"], r["prompt"]).ratio() > args.dedup),
                   None)
        if dup is None:
            kept.append(r)
        else:
            r["bucket"], r["reason"] = "reject", f"与「{dup['prompt'][:16]}」近重复"

    # 落盘
    def tier(r: dict) -> str:
        """把「可训练」再分两档：推荐 / 边缘。

        推荐 = 答案 ≥ 50 字 + 复读低 + 结尾有句读（读起来像一段完整回应）。
        边缘的也留档，但默认不进训练，等用户逐条点。
        """
        if r["bucket"] != "sft":
            return ""
        a = r["answer"]
        if len(a) >= 50 and ngram_repeat(a) < 0.35 and re.search(r"[。！？…]$", a.strip()):
            return "推荐"
        return "边缘"

    for r in rows:
        r["tier"] = tier(r)

    def write_jsonl(name: str, items: list[dict], with_meta: bool = True) -> None:
        p = OUTDIR / name
        with open(p, "w", encoding="utf-8") as f:
            for r in items:
                out = {"prompt": "问：" + r["prompt"] + "\n答：", "answer": r["answer"]}
                if with_meta:
                    out["_meta"] = {"file": r["file"], "arm": r["arm"], "tokens": r["old_tokens"]}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"  {name:<22}{len(items):>3} 条")

    print("== 落盘 ==")
    write_jsonl("shen_sft.jsonl", [r for r in rows if r["bucket"] == "sft"])
    write_jsonl("shen_adv.jsonl", [r for r in rows if r["bucket"] == "adv"])
    write_jsonl("shen_86.jsonl", rows)
    (OUTDIR / "shen_86.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                         encoding="utf-8")

    # 边界样本给人看
    lines = ["# 86 条「陈深」问答：分堆与理由", "",
             f"来源 `docs/evidence-20261030/shen_qa.json`（86 条逐字提取）。"
             f"共 **{len(rows)}** 条。", ""]
    for b, title in (("sft", "可训练（友好、答案干净）"),
                     ("adv", "对抗/不友好（只做评测）"),
                     ("reject", "丢弃")):
        sel = [r for r in rows if r["bucket"] == b]
        lines += [f"## {title} · {len(sel)} 条", "",
                  "| 题 | 答案（截断） | token | 理由 |", "|---|---|---|---|"]
        for r in sel:
            a = r["answer"].replace("\n", " ").replace("|", "\\|")[:60]
            lines.append(f"| {r['prompt'][:34]} | {a} | {r['old_tokens']} | {r['reason'] or '—'} |")
        lines.append("")
    rec_sel = [r for r in rows if r.get("tier") == "推荐"]
    lines += ["## ✅ 我推荐的（先看这批）", "", f"共 {len(rec_sel)} 条。判断依据：答案 ≥50 字、"
              "3-gram 重复 <0.35、结尾有句读。", ""]
    for r in rec_sel:
        lines += [f"**题**：{r['prompt']}", "", f"**答**：{r['answer']}", "",
                  f"`{r['arm']} · {r['old_tokens']} token · {r['file']}`", ""]
    (OUTDIR / "shen_review.md").write_text("\n".join(lines), encoding="utf-8")

    tot = len(rows)
    for b in ("sft", "adv", "reject"):
        n = sum(1 for r in rows if r["bucket"] == b)
        print(f"  {b:<6}{n:>3} 条（{n / tot:.0%}）")
    print(f"  共 {tot} 条 · 审阅清单 {OUTDIR}/shen_review.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
