#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从中文维基 shard 里抽「实体-属性」事实，改写成可机判的一问一答。

背景（task-3）
--------------
pilot 语料 `/root/autodl-tmp/corpus-knowledge-cpt/pilotA|pilotB` 的 wiki 部分来自
`corpus-v2-full-v8ianneal-code18d/new_encyclopedia/zhwiki_clean__zhwiki_p0_000[1-4].bin`。
本脚本只从 **shard 0001** 抽事实 —— 这一片在 A/B 两臂里都有，A 看 ~0.75 遍、B 看 ~3 遍，
所以同一批题可以同时回答「1/5 全量预算够不够」和「重复够时机理上行不行」。

对照组：从 shard 0006/0007/0008 抽同样格式的事实 —— 它们在 2B 池里、但**不在 pilot
切片里**（pilot 只含 0001-0004），所以 pilot 训练时 0 暴露。若 pilot 在这批题上也涨，
说明涨的是"问答格式适应"而不是"事实"。

输出（stdout，一行一个 JSON）：
  {"kind": "probe"|"control", "shard": "...0001.bin", "type": "birth_year",
   "entity": "...", "attr": "...", "q": "...", "answer": "...",
   "accept": [...], "evidence": "...", "article_len": 1234}

用法：
    python ops/data/_extract_fact_probe.py --probe-shard 0001 > candidates.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

import numpy as np

SRC = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/new_encyclopedia")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1


def load_tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOK))


def iter_articles(path: pathlib.Path, tok, windows: int, win: int, rng: random.Random):
    """随机窗口读 shard，按 EOS 切文章；跳过窗口首尾被截断的半篇。"""
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(arr)
    seen_start = 0
    for _ in range(windows):
        start = rng.randrange(0, max(1, n - win - 1))
        seg = np.asarray(arr[start:start + win], dtype=np.int64)
        # 去掉开头半篇：跳到第一个 EOS
        eos_idx = np.flatnonzero(seg == EOS)
        if len(eos_idx) < 3:
            continue
        a, b = eos_idx[0] + 1, eos_idx[-1] + 1
        body = seg[a:b]
        # 切文章
        bounds = np.flatnonzero(body == EOS)
        prev = 0
        for bidx in bounds:
            ids = body[prev:bidx]
            cur0 = prev
            prev = bidx + 1
            if len(ids) < 30:
                continue
            yield ids[:1400].tolist(), int(start + a + cur0)


def decode(tok, ids) -> str:
    return tok.decode(ids)


# ── 文章 → 首句 / 实体 ──────────────────────────────────────────────
#: 维基正文首段：标题通常就是首词，紧跟着「（」「，」或「是」。
_RE_ENT = re.compile(r"^([^（，。；、：\s|{}\[\]<>#*]{2,15}?)(?=[（，。是])")
_RE_ENT_BOOK = re.compile(r"^《([^》\n]{1,20})》")
#: 明显是模板/维护页/列表页的开头，整篇跳过
_RE_BAD_START = re.compile(r"^(\{\{|__|\||\*|#|==|\{\{|\[\[|image:|file:|category:)", re.I)


def clean(s: str) -> str:
    #: 去掉语料里因英文/外文缺失留下的空白括号，收敛成「（）」
    s = re.sub(r"（[\s，；、·]*）", "（）", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def first_sentence(s: str) -> str:
    m = re.search(r"[。！？\n]", s)
    return s[:m.start()] if m else s[:200]


def entity_of(s: str):
    """返回 (实体名, 是否书名)。"""
    m = _RE_ENT_BOOK.match(s)
    if m:
        return m.group(1), True, s[m.end():]
    m = _RE_ENT.match(s)
    if m:
        return m.group(1), False, s[m.end():]
    return None, False, s


def sentence_of(s: str, pos: int) -> str:
    a = max(s.rfind("。", 0, pos), s.rfind("\n", 0, pos)) + 1
    b = s.find("。", pos)
    b = len(s) if b < 0 else b + 1
    return s[a:b].strip()


_NUM = r"[0-9][0-9,\.]*"
_UNIT = r"(?:平方千米|平方公里|平方公里|千米|公里|米|厘米|毫米|吨|噸)"


def candidates(text: str):
    """从一篇文章的首段抽候选事实。text 已 decode。"""
    s = clean(text)
    if len(s) < 30 or _RE_BAD_START.match(s):
        return []
    ent, is_book, rest = entity_of(s)
    if not ent or len(ent) < 2:
        return []
    sent = first_sentence(s)
    out = []

    def add(kind, attr, q, ans, accept=None):
        out.append(dict(type=kind, entity=ent, attr=attr, q=q, answer=ans,
                        accept=accept or [ans], evidence=sent))

    # 1) 生年：ENT（1914年 / ENT（1914年3月5日
    if not is_book:
        m = re.match(r"^（((?:1[89]|20)\d{2})年", rest)
        if m:
            y = m.group(1)
            add("birth_year", "出生年", f"{ent}出生于哪一年？", y + "年",
                [y + "年", y])

    # 2) 原名 / 本名 / 幼名 / 又名
    if not is_book:
        m = re.match(r"^[（][^）]{0,40}[）][，、]?(原名|本名|幼名|又名)"
                     r"([^，。；、（）]{1,12})", rest)
        if not m:
            m = re.match(r"^[，、](原名|本名|幼名|又名)([^，。；、（）]{1,12})", rest)
        if m:
            add("original_name", m.group(1), f"{ent}的{m.group(1)}是什么？",
                m.group(2))

    # 3) 字 / 号
    if not is_book:
        m = re.search(r"^[（][^）]{0,40}[）][^。]{0,20}?[，、]字"
                      r"([^，。；、（）]{1,4})(?=[，。；、（）])", rest)
        if m:
            add("courtesy_name", "字", f"{ent}的字是什么？", m.group(1))

    # 4) 别名类
    if not is_book:
        m = re.search(r"^[（][^）]{0,40}[）]?[^。]{0,30}?[，、]"
                      r"(又称|又稱|俗称|俗稱|简称|簡稱|全称|全稱|旧称|舊稱|通称|通稱)"
                      r"([^，。；、（）]{2,15})", rest)
        if m:
            add("alias", m.group(1), f"{ent}的{m.group(1)}是什么？", m.group(2))

    # 5) 首都：ENT（…）是<国家>的首都
    if not is_book:
        m = re.search(r"^[（][^）]{0,40}[）]?[^。]{0,12}?是([^，。；、（）]{2,14})的(首都|首府)", rest)
        if m:
            add("capital", "首都", f"{m.group(1)}的{m.group(2)}是哪里？", ent)

    # 6) 最高峰
    if not is_book:
        m = re.search(r"^[^。]{0,60}?最高峰(?:是|为|為)([^，。；、（）]{2,10})", rest)
        if m:
            add("highest_peak", "最高峰", f"{ent}的最高峰是哪座山？", m.group(1))

    # 7) 成立 / 始建 / 建于
    if not is_book:
        m = re.search(r"^[^。]{0,40}?(成立|创建|創辦|创办|始建于|始建於|建于|建於)"
                      r"(?:于|於)?((?:1[89]|20)\d{2})年", rest)
        if m:
            add("founded_year", m.group(1), f"{ent}成立于哪一年？", m.group(2) + "年",
                [m.group(2) + "年", m.group(2)])

    # 8) 数值属性
    if not is_book:
        m = re.search(r"^[^。]{0,40}?(全长|全長|长度|長度|高度|直径|直徑|面积|面積|海拔)"
                      r"(?:约|約|为|為|是|达|達)?(" + _NUM + r")(" + _UNIT + r")", rest)
        if m:
            attr, val, unit = m.group(1), m.group(2), m.group(3)
            add("numeric", attr, f"{ent}的{attr}约是多少{unit}？", val + unit,
                [val + unit, val])

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-shard", default="0001")
    ap.add_argument("--control-shards", default="0006,0007,0008")
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--win", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()

    tok = load_tok()
    rng = random.Random(a.seed)
    plan = [("probe", a.probe_shard)]
    plan += [("control", x) for x in a.control_shards.split(",") if x]
    for kind, sh in plan:
        path = SRC / f"zhwiki_clean__zhwiki_p0_{sh}.bin"
        n_art = n_cand = 0
        for ids, off in iter_articles(path, tok, a.windows, a.win, rng):
            n_art += 1
            txt = decode(tok, ids)
            for c in candidates(txt):
                c.update(kind=kind, shard=f"zhwiki_p0_{sh}.bin", article_offset_token=off)
                print(json.dumps(c, ensure_ascii=False))
                n_cand += 1
        print(f"# {kind} shard {sh}: articles={n_art} candidates={n_cand}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
