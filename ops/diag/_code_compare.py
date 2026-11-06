# -*- coding: utf-8 -*-
"""只读对照：code_sc vs dl_code 的体裁构成（不碰训练进程）。

回答一件事：0.56 nat 的差，是不是「两种完全不同的代码语料」造成的。
输出：语言标记占比、行长/缩进/注释统计、模板化程度、可读样本。
"""
import json
import pathlib
import random
import re

import numpy as np

TOK = pathlib.Path("/root/autodl-tmp/tok65k/tokenizer.json")
PROFILES = {
    "code_sc": pathlib.Path("/root/autodl-tmp/corpus-v20/code_sc"),
    "dl_code": pathlib.Path("/root/autodl-tmp/corpus-v21/dl_code"),
}
NBLOCK, BLOCK = 200, 512
SEED = 20261106

from tokenizers import Tokenizer  # noqa: E402

tk = Tokenizer.from_file(str(TOK))
print("分词器词表 =", tk.get_vocab_size(), "· 文件 =", TOK)

#: 语言 / 体裁标记（出现次数，后面换算成「每千块命中多少块」）
MARK = {
    "py_def":    re.compile(r"^\s*(async )?def \w+\(", re.M),
    "py_import": re.compile(r"^\s*(from [\w.]+ import|import [\w.]+)", re.M),
    "js_func":   re.compile(r"function \w+\(|=>\s*\{|const \w+ =", re.M),
    "html_tag":  re.compile(r"<(html|div|span|body|head)\b|</\w+>", re.M),
    "xml_decl":  re.compile(r"<\?xml|<!DOCTYPE", re.M),
    "java_cs":   re.compile(r"public (class|static|void)|System\.out|using System", re.M),
    "c_include": re.compile(r"^\s*#include\b|int main\s*\(", re.M),
    "cpp_std":   re.compile(r"std::|template\s*<|->\w+\(", re.M),
    "rust_go":   re.compile(r"\bfn \w+\(|impl \w+|\bfunc \w+\(", re.M),
    "sql":       re.compile(r"\b(SELECT|INSERT INTO|CREATE TABLE)\b", re.M),
    "shell":     re.compile(r"^\s*(#!/bin/(ba)?sh|echo |sudo |apt-get)", re.M),
    "cjk":       re.compile(r"[\u4e00-\u9fff]"),
}
#: 中国大陆 OJ（在线判题）题面模板 —— 若 dl_code 大量命中，说明是「题目+题解」
OJ = re.compile(r"(题目描述|输入格式|输出格式|样例输入|样例输出|数据范围|解题思路|"
                r"时间限制|内存限制|考点|算法分析)")
COMMENT = re.compile(r"^\s*(#|//|/\*|\*|--)")


def windows(shards, rng):
    out = []
    for _ in range(NBLOCK):
        sh = rng.choice(shards)
        n = sh.stat().st_size // 2
        if n <= BLOCK + 2:
            continue
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        off = rng.randrange(0, n - BLOCK - 1)
        out.append(np.asarray(mm[off:off + BLOCK], dtype=np.int64))
    return out


summary = {}
for name, d in PROFILES.items():
    shards = sorted(p for p in d.glob("*.bin") if p.stat().st_size > 1 << 20)
    rng = random.Random(SEED)
    blocks = windows(shards, rng)
    texts = []
    for b in blocks:
        ids = [int(t) for t in b if t not in (0, 1)]       #: 去 pad / EOS
        if ids:
            texts.append(tk.decode(ids))
    blob = "\n".join(texts)

    st = {}
    st["分片数"] = len(shards)
    st["字节"] = sum(p.stat().st_size for p in shards)
    st["抽样块"] = len(texts)
    st["字符数"] = len(blob)
    st["ASCII 占比"] = sum(1 for c in blob if ord(c) < 128) / max(1, len(blob))
    st["CJK 占比"] = len(re.findall(r"[\u4e00-\u9fff]", blob)) / max(1, len(blob))

    #: 语言标记：命中块数 / 总块数
    hit = {}
    for k, pat in MARK.items():
        hit[k] = sum(1 for t in texts if pat.search(t))
    st["语言标记(命中块%)"] = {k: round(100 * v / max(1, len(texts)), 1) for k, v in hit.items()}

    #: OJ 题面模板
    oj = sum(1 for t in texts if OJ.search(t))
    st["OJ 题面模板(块%)"] = round(100 * oj / max(1, len(texts)), 1)
    oj_terms = {}
    for kw in OJ.pattern.strip("()").split("|"):
        oj_terms[kw] = blob.count(kw)
    st["OJ 关键词计数"] = {k: v for k, v in oj_terms.items() if v}

    #: 行长 / 缩进 / 注释
    lines = [ln for ln in blob.splitlines() if ln.strip()]
    lens = [len(ln) for ln in lines]
    lens.sort()
    st["非空行数"] = len(lines)
    st["行长 中位"] = lens[len(lens) // 2] if lens else 0
    st["行长 p90"] = lens[int(len(lens) * .9)] if lens else 0
    tabs = sum(1 for ln in lines if ln.startswith("\t"))
    sps = sum(1 for ln in lines if ln.startswith("  "))
    st["缩进 tab%"] = round(100 * tabs / max(1, len(lines)), 1)
    st["缩进 space%"] = round(100 * sps / max(1, len(lines)), 1)
    st["注释行%"] = round(100 * sum(1 for ln in lines if COMMENT.match(ln)) / max(1, len(lines)), 1)

    #: 重复度：块内「不同行占比」——模板化文本会很低
    uniq = []
    for t in texts:
        ls = [x.strip() for x in t.splitlines() if x.strip()]
        if len(ls) >= 5:
            uniq.append(len(set(ls)) / len(ls))
    st["块内不同行占比 中位"] = round(float(np.median(uniq)), 3) if uniq else None

    summary[name] = st

print("\n=== 对照表 ===")
keys = list(summary["code_sc"])
for k in keys:
    a, b = summary["code_sc"][k], summary["dl_code"][k]
    if isinstance(a, dict):
        continue
    print("  %-22s %18s %18s" % (k, a, b))
print("\n  --- 语言标记（命中块 %）---")
for k in summary["code_sc"]["语言标记(命中块%)"]:
    a = summary["code_sc"]["语言标记(命中块%)"][k]
    b = summary["dl_code"]["语言标记(命中块%)"][k]
    print("  %-22s %17.1f%% %17.1f%%" % (k, a, b))
print("\n  --- OJ 关键词 ---")
for name in PROFILES:
    print("  %-10s %s" % (name, summary[name]["OJ 关键词计数"]))

print("\n=== 可读样本（每个 profile 3 段，各 320 字）===")
for name, d in PROFILES.items():
    shards = sorted(p for p in d.glob("*.bin") if p.stat().st_size > 1 << 20)
    rng = random.Random(SEED + 1)
    print("\n" + "=" * 70)
    print("###", name)
    for i in range(3):
        sh = rng.choice(shards)
        n = sh.stat().st_size // 2
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        off = rng.randrange(0, max(1, n - 400))
        ids = [int(t) for t in np.asarray(mm[off:off + 400], dtype=np.int64) if t not in (0, 1)]
        txt = tk.decode(ids).replace("\n", " ⏎ ")[:320]
        print("  [%s @%d] %s" % (sh.name, off, txt))

pathlib.Path("/root/_code_compare.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n写出 /root/_code_compare.json")
