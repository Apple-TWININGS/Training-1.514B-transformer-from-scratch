#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""从 13 份原创小说 txt 建续写式 SFT（用户指定用 DOCX 正文，HTML 游戏版太碎）。

与 v2（只用 HTML）的区别：
  · 语料从 74,567 字 -> 234,392 字（13 份 DOCX，约 3 倍）
  · 每份文件标 POV（第一/第三人称），便于核对一致性
  · 标题行/极短行剔除
  · 段落边界滑窗：前文 520-880 字 / 后续 240-440 字
  · 13-gram Jaccard ≥0.6 去重

输出：D:/_work/novel_sft/novel_cont_docx.jsonl
"""
import io
import json
import os
import re
import statistics as st

TXT = r"D:\_work\novel_sft\txt"
OUT = r"D:\_work\novel_sft\novel_cont_docx.jsonl"
PRE_MIN, PRE_MAX = 520, 880
ANS_MIN, ANS_MAX = 240, 440


def load(name):
    txt = io.open(os.path.join(TXT, name + ".txt"), encoding="utf-8").read()
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in txt.split("\n")]
    paras = [p for p in paras if len(p) >= 12]          #: 剔标题行/极短行
    return paras


def pov(paras):
    """粗判视角：第一人称句首「我」的比例。"""
    n = sum(1 for p in paras if p[:2] in ("我，", "我。", "我 ", "我刚", "我正", "我站"))
    n += sum(1 for p in paras if p.startswith("我"))
    tot = max(1, len(paras))
    return 1.0 * n / tot


def cut(paras):
    """段落边界滑窗：前文 520-880 / 后续 240-440。"""
    text, bounds = "", []
    for p in paras:
        if text:
            text += "\n"
        text += p
        bounds.append(len(text))
    if len(text) < PRE_MIN + ANS_MIN:
        return []
    out = []
    for st in [0] + bounds[:-1]:
        pre_end = None
        for b in bounds:
            if b <= st or b - st < PRE_MIN:
                continue
            if b - st <= PRE_MAX:
                pre_end = b
            else:
                pre_end = pre_end or b
                break
        if pre_end is None or not (PRE_MIN <= pre_end - st <= PRE_MAX * 1.3):
            continue
        ans_end = None
        for b in bounds:
            if b <= pre_end or b - pre_end < ANS_MIN:
                continue
            if b - pre_end <= ANS_MAX:
                ans_end = b
            else:
                ans_end = ans_end or b
                break
        if ans_end is None or not (ANS_MIN <= ans_end - pre_end <= ANS_MAX * 1.3):
            continue
        out.append((text[st:pre_end], text[pre_end:ans_end]))
    return out


def grams(s, n=13):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + n] for i in range(len(s) - n + 1)}


FILES = ["第四维风险对冲", "穿越", "陈深的故事",
         "陈深：从代码到人间", "兄弟", "平行宇宙V2（用这版）", "霸总考研实录",
         "拉尼亚凯亚", "异步收敛", "牛马", "陈远之：我是大模型转世", "10个结局"]
#: 非小说：技术教程，单独产出给「长文技术写作」用，不进小说版
TECH = ["机器学习与分布式系统"]


def main():
    rows, per = [], {}
    for f in FILES + TECH:
        try:
            paras = load(f)
        except Exception:
            continue
        pairs = cut(paras)
        per[f] = dict(chars=sum(len(p) for p in paras), paras=len(paras),
                      pairs=len(pairs), pov=round(pov(paras), 2))
        for p, a in pairs:
            rows.append({"prompt": "请接着往下写。\n" + p + "\n", "answer": a,
                         "tag": "novel_cont" if f not in TECH else "longform_tech",
                         "src": f})

    #: 分两路去重（小说 / 技术）
    outs = {"novel_cont": [], "longform_tech": []}
    gsets = {"novel_cont": [], "longform_tech": []}
    for r in rows:
        g = grams(r["prompt"] + r["answer"])
        t = r["tag"]
        if any((len(g & x) / max(1, len(g | x))) >= 0.6 for x in gsets[t]):
            continue
        gsets[t].append(g)
        outs[t].append(r)
    kept = outs["novel_cont"]

    for tag, path in (("novel_cont", OUT),
                      ("longform_tech", OUT.replace(".jsonl", "_tech.jsonl"))):
        with io.open(path, "w", encoding="utf-8") as fh:
            for r in outs[tag]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("%-24s %7s %6s %6s %5s" % ("文件", "字数", "段数", "候选", "POV"))
    for k, v in sorted(per.items(), key=lambda kv: -kv[1]["chars"]):
        print("%-24s %7d %6d %6d %5.2f" % (k[:24], v["chars"], v["paras"], v["pairs"], v["pov"]))
    L = [len(r["prompt"]) for r in kept]
    A = [len(r["answer"]) for r in kept]
    print("\n小说版：候选 %d -> 去重后 **%d**" % (len([r for r in rows if r["tag"] == "novel_cont"]), len(kept)))
    print("技术写作：去重后 %d 条 -> %s" % (len(outs["longform_tech"]),
                                            OUT.replace(".jsonl", "_tech.jsonl")))
    print("前文 中位 %d（%d-%d）· 后续 中位 %d（%d-%d）"
          % (st.median(L), min(L), max(L), st.median(A), min(A), max(A)))
    print("写出 %s" % OUT)
    for r in kept[:2]:
        print("-" * 70)
        print("P:", r["prompt"][:240].replace("\n", " / "))
        print("A:", r["answer"][:200].replace("\n", " / "))


if __name__ == "__main__":
    main()
