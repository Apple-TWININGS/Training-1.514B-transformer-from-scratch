# -*- coding: utf-8 -*-
"""清洗 ultrafine_zh / books_zh（2026-11-12）

依据 `ops/diag/_quality_scan.py` 的扫描结果：

ultrafine_zh
  · 重复标点 3,647 处 / 2,000 万字（zh_web 只有 8 处）→ 折叠 ``，，，`` ``。。。``
  · 句式模板单一（"怎样/如何/有哪些"）→ 保留内容，只做标点与空白规整
  · 段落重复 0% → 不需要去重

books_zh
  · 段落重复 15.5%（版权页、盗版广告行）→ 段落级 sha1 去重
  · 导航垃圾 0.26/万字（``找电子书/电影/考研/教程破解软件``）→ 正则删行
  · 长 ASCII 12.69/万字（英文学术书混排）→ 只删「整行几乎纯 ASCII 且无 CJK」的导航行

产物写到 ``<out-root>/<bucket>/<base>_<i>.bin``，**不改动原始分片**，等下次重启再切换。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys

import numpy as np

CJK = re.compile(r"[\u4e00-\u9fff]")
REP_PUNCT = re.compile(r"([，。！？；：、])\1{1,}")
MULTI_SPACE = re.compile(r"[ \t\u3000]{2,}")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
NAV_LINE = re.compile(
    r"(找电子书|免费下载|破解软件|关注公众号|扫码关注|版权归|免责声明|"
    r"点击查看|本书由.{0,12}整理|更多精彩|请记住本站|www\.|http)", re.I)
MOSTLY_ASCII = re.compile(r"^[\x00-\x7f\s]{40,}$")


def clean_ultrafine(text: str) -> str:
    t = CTRL.sub("", text)
    t = REP_PUNCT.sub(r"\1", t)              #: ，，，→，
    t = MULTI_SPACE.sub(" ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t


class BooksCleaner:
    """books_zh：段落级去重 + 导航行过滤（状态跨分片保持）。"""

    def __init__(self):
        self.seen = set()
        self.dropped_dup = 0
        self.dropped_nav = 0

    def clean(self, text: str) -> str:
        out = []
        for para in text.split("\n"):
            if not para.strip():
                out.append("")
                continue
            if NAV_LINE.search(para) or MOSTLY_ASCII.match(para):
                self.dropped_nav += 1
                continue
            key = hashlib.sha1("".join(CJK.findall(para))[:40].encode()).hexdigest()
            if len("".join(CJK.findall(para))) >= 20:
                if key in self.seen:
                    self.dropped_dup += 1
                    continue
                self.seen.add(key)
            out.append(para)
        t = "\n".join(out)
        t = MULTI_SPACE.sub(" ", CTRL.sub("", t))
        return re.sub(r"\n{3,}", "\n\n", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True, choices=["ultrafine_zh", "books_zh"])
    ap.add_argument("--src", default=None, help="默认 corpus-v21/<bucket>")
    ap.add_argument("--out-root", default="/root/autodl-tmp/corpus-v22")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--max-bins", type=int, default=0, help="只处理前 N 个分片（调试用）")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)

    src = a.src or f"/root/autodl-tmp/corpus-v21/{a.bucket}"
    dst = os.path.join(a.out_root, a.bucket)
    os.makedirs(dst, exist_ok=True)
    bins = [f for f in sorted(os.listdir(src)) if f.endswith(".bin")]
    if a.max_bins:
        bins = bins[:a.max_bins]

    reader = tok if a.bucket == "ultrafine_zh" else BooksCleaner()
    tin = tout = 0
    print(f"[{a.bucket}] {len(bins)} 个分片 → {dst}", flush=True)
    for i, f in enumerate(bins):
        p = os.path.join(src, f)
        if os.path.getsize(p) == 0:
            continue
        arr = np.asarray(np.memmap(p, dtype=np.uint16, mode="r"))
        ids = arr.astype(np.int64, copy=False).tolist()
        txt = tok.decode(ids)
        tin += len(ids)
        if a.bucket == "ultrafine_zh":
            new = clean_ultrafine(txt)
        else:
            new = reader.clean(txt)
        out_ids = tok.encode(new).ids
        tout += len(out_ids)
        arr_out = np.asarray(out_ids, dtype=np.uint16)
        op = os.path.join(dst, f.replace(".bin", "_clean.bin"))
        arr_out.tofile(op)
        print(f"  {f}  {len(ids):>10,} → {len(out_ids):>10,} token "
              f"({100*(1-len(out_ids)/max(1,len(ids))):.1f}% 缩减)", flush=True)

    if isinstance(reader, BooksCleaner):
        print(f"  删段落：导航/纯ASCII {reader.dropped_nav:,} · 重复 {reader.dropped_dup:,}")
    print(f"[{a.bucket}] 合计 {tin:,} → {tout:,} token（缩减 {100*(1-tout/max(1,tin)):.2f}%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
