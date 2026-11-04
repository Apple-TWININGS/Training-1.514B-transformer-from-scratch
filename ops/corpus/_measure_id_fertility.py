#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""测印尼语在**现有 65k 分词器**上的压缩率（tokens/char）。

为什么先测这个
--------------
要不要把印尼语加进 1B 语料，第一道坎不是数据量，而是**分词器吃不吃得动**：
65k 词表是中文+英文主导训出来的，如果印尼语 fertility（token/字符）远高于英文，
同样字符数就要多花 1.5–2 倍算力，还挤占中文/英文的份额。

做法
----
从 id.wikipedia 的 REST API 抓若干篇正文（约 200–400 KB），用本仓库的 tokenizer65k 编码，
统计 tokens/char，并与中文/英文各抓一段做对照。
"""
from __future__ import annotations

import json
import re
import urllib.request

TOK = "checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json"
UA = {"User-Agent": "corpus-research/1.0 (contact: local)"}
API = "https://{lang}.wikipedia.org/api/rest_v1/page/random/summary"


def grab(lang: str, n: int = 6) -> str:
    parts = []
    for _ in range(n):
        try:
            req = urllib.request.Request(API.format(lang=lang), headers=UA)
            d = json.loads(urllib.request.urlopen(req, timeout=30).read())
            parts.append(f"{d.get('title','')}\n{d.get('extract','')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {lang} 抓取失败 {type(e).__name__}")
    return "\n\n".join(parts)


def main() -> int:
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(TOK)
    print(f"分词器 vocab {tk.get_vocab_size()}\n")
    print(f"{'语言':<10}{'字符数':>10}{'token数':>10}{'token/字符':>12}{'每 token 字符':>14}")
    for lang, name in (("id", "印尼语"), ("en", "英语"), ("zh", "中文")):
        text = grab(lang)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 200:
            print(f"{name:<10} 抓不到样本")
            continue
        ids = tk.encode(text).ids
        print(f"{name:<10}{len(text):>10,}{len(ids):>10,}{len(ids) / len(text):>12.3f}"
              f"{len(text) / max(len(ids), 1):>14.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
