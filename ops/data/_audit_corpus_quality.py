# -*- coding: utf-8 -*-
"""语料体检（002）：抽样解码，看去重、质量过滤、模板垃圾、语言纯度、EOS。

指标：
  · EOS/千 token：会不会停
  · 5-gram 重复率：同一片内自我复读（模板/滚屏）
  · 跨 profile 8-gram 重合：两份语料是不是同一批内容改个名（去重没做干净）
  · 中文占比：语言过滤
  · 样板词命中率：'版权所有' '登录' 'http' '下载App' 等网页噪声
"""
import collections
import pathlib
import random

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOTS = [pathlib.Path("/root/autodl-tmp/corpus-v21"), pathlib.Path("/root/autodl-tmp/corpus-v20")]
PROFILES = ["books_zh", "public_domain", "books_v5", "ultrafine_zh", "skypile_worker",
            "zh_extra", "news", "wiki_zh", "md_gov", "judgement_zh", "novel", "qa_v2"]
BOILER = ("版权所有", "登录", "注册", "http", "下载App", "扫描二维码", "免责声明", "资料来源",
          "责任编辑", "点击查看", "公众号", "转载")
CJK = lambda s: sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")  # noqa: E731

tok = Tokenizer.from_file(TOK)
rnd = random.Random(20261122)


def shard(prof: str):
    for root in ROOTS:
        d = root / prof
        if d.is_dir():
            fs = [f for f in sorted(d.glob("*.bin")) if f.stat().st_size > 1 << 20]
            if fs:
                return rnd.choice(fs)
    return None


def sample(prof: str, n: int = 60_000) -> str:
    p = shard(prof)
    if p is None:
        return ""
    a = np.memmap(p, dtype=np.uint16, mode="r")
    if len(a) <= n:
        seg = np.asarray(a)
    else:
        st = rnd.randrange(0, len(a) - n)
        seg = np.asarray(a[st:st + n])
    return tok.decode([int(x) for x in seg if int(x) != 1])


grams = {}
print(f"{'profile':<16}{'EOS/千':>8}{'中文%':>7}{'5gram重复':>10}{'样板%':>7}{'字数':>8}")
for prof in PROFILES:
    txt = sample(prof)
    if not txt:
        print(f"{prof:<16}{'（无）':>8}")
        continue
    p = shard(prof)
    a = np.memmap(p, dtype=np.uint16, mode="r")
    seg = np.asarray(a[:min(len(a), 200_000)])
    eos = float((seg == 1).mean()) * 1000
    n = len(txt)
    zh = CJK(txt) / max(1, n)
    g = [txt[i:i + 5] for i in range(0, max(1, n - 5), 5)]
    dup = 1.0 - len(set(g)) / max(1, len(g))
    boil = sum(1 for b in BOILER if b in txt) / len(BOILER)
    print(f"{prof:<16}{eos:>8.3f}{zh:>7.1%}{dup:>10.1%}{boil:>7.0%}{n:>8,}")
    grams[prof] = set(txt[i:i + 8] for i in range(0, max(1, n - 8), 1))

#: 跨 profile 重合（≥3% 说明两份语料高度重叠）
names = list(grams)
print("\n跨 profile 8-gram 重合（>3% 标 ⚠️）：")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = grams[names[i]], grams[names[j]]
        if not a or not b:
            continue
        inter = len(a & b) / max(1, min(len(a), len(b)))
        if inter > 0.03:
            print(f"  ⚠️ {names[i]} × {names[j]}: {inter:.1%}")
print("（无输出 = 没有发现明显跨桶重叠）")
