# -*- coding: utf-8 -*-
"""清洗 mnbvc_clean / novel（2026-11-12）

依据全桶质检（每桶 600 万 token）：
  mnbvc_clean  导航 9.75/万字 · 长ASCII 9.74/万字 · 重复标点 560 · ASCII 25.2%
  novel        重复标点 975 · 导航 2.07/万字 · 病句 0.87/万字

规则（按桶区分强度）：
  nav   —— 删「站点导航/版权/下载」整行、删超长 URL/代码行
  punct —— 折叠 ``，，，`` ``。。。`` 等重复标点；规整空白
  shrink —— 删「中文不足 8 字且 ASCII 超 20 字」的行（导出页的残留）

产物写 ``/root/autodl-tmp/corpus-v22/<bucket>/<name>_clean.bin``，原始分片不动。
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np

CJK = re.compile(r"[\u4e00-\u9fff]")
NAV_LINE = re.compile(
    r"(破解|电子书|免费下载|关注公众号|扫码关注|版权归|免责声明|点击查看|"
    r"本书由|更多精彩|请记住本站|www\.|https?://|Copyright|All rights reserved|"
    r"上一篇|下一篇|相关阅读|返回列表|下载APP)", re.I)
LONG_ASCII_LINE = re.compile(r"^[\x00-\x7f]{60,}$")
MOSTLY_ASCII_SHORT_CJK = re.compile(r"^[\x00-\x7f\s]{20,}$")
REP_PUNCT = re.compile(r"([，。！？；：、])\1{1,}")
MULTI_SPACE = re.compile(r"[ \t\u3000]{2,}")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

RULES = {
    "mnbvc_clean": {"nav": True, "punct": True, "shrink": True},
    "novel": {"nav": True, "punct": True, "shrink": False},
}


def clean_text(txt: str, rules: dict):
    lines, dropped_nav, dropped_ascii = [], 0, 0
    for line in txt.split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if rules["nav"] and NAV_LINE.search(s):
            dropped_nav += 1
            continue
        if rules["nav"] and LONG_ASCII_LINE.match(s):
            dropped_ascii += 1
            continue
        if rules.get("shrink") and MOSTLY_ASCII_SHORT_CJK.match(s) and len(CJK.findall(s)) < 8:
            dropped_ascii += 1
            continue
        lines.append(line)
    out = "\n".join(lines)
    if rules["punct"]:
        out = REP_PUNCT.sub(r"\1", out)
    out = MULTI_SPACE.sub(" ", CTRL.sub("", out))
    return re.sub(r"\n{3,}", "\n\n", out), dropped_nav, dropped_ascii


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True, choices=list(RULES))
    ap.add_argument("--src", default=None)
    ap.add_argument("--out-root", default="/root/autodl-tmp/corpus-v22")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--max-bins", type=int, default=0)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    rules = RULES[a.bucket]

    src = a.src or f"/root/autodl-tmp/corpus-v21/{a.bucket}"
    dst = os.path.join(a.out_root, a.bucket)
    os.makedirs(dst, exist_ok=True)
    bins = [f for f in sorted(os.listdir(src)) if f.endswith(".bin")]
    if a.max_bins:
        bins = bins[:a.max_bins]
    print(f"[{a.bucket}] {len(bins)} 片 · 规则 {rules}", flush=True)

    tin = tout = dnav = dascii = 0
    for f in bins:
        p = os.path.join(src, f)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            continue
        arr = np.asarray(np.memmap(p, dtype=np.uint16, mode="r"))
        ids = arr.astype(np.int64, copy=False).tolist()
        tin += len(ids)
        new, nnav, nascii = clean_text(tok.decode(ids), rules)
        dnav += nnav
        dascii += nascii
        out_ids = tok.encode(new).ids
        tout += len(out_ids)
        np.asarray(out_ids, dtype=np.uint16).tofile(
            os.path.join(dst, f.replace(".bin", "_clean.bin")))
        print(f"  {f}  {len(ids):>11,} → {len(out_ids):>11,} "
              f"({100*(1-len(out_ids)/max(1,len(ids))):.1f}%)  删行 导航 {nnav:,} / ASCII {nascii:,}",
              flush=True)
    print(f"[{a.bucket}] 合计 {tin:,} → {tout:,}（缩减 {100*(1-tout/max(1,tin)):.2f}%）"
          f" · 删行 导航 {dnav:,} · ASCII {dascii:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
