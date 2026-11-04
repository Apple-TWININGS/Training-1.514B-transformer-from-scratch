"""在 v20 里查「四大名著 / 金庸古龙 / 唐诗宋词」到底有没有、有多少。

做法：从候选 profile 的分片里解码一部分 token，用关键词统计命中次数。
比看 profile 名字可靠——文件名是人起的，内容不会骗人。
"""
import json
import re
import sys
import pathlib

import numpy as np
from tokenizers import Tokenizer

MAN = pathlib.Path("/root/autodl-tmp/corpus-v20/manifest.json")
TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
m = json.loads(MAN.read_text())
P = m["profiles"]

#: 要查的 profile（小说/文学/古典/百科/问答）
TARGETS = ["novel", "ic2_lit", "public_domain", "md_book", "wiki_zh", "qa"]

KEYS = {
    "红楼梦": "红楼梦", "三国演义": "三国演义", "水浒传": "水浒传", "西游记": "西游记",
    "金庸": "金庸", "古龙": "古龙", "射雕": "射雕", "天龙八部": "天龙八部",
    "李白": "李白", "杜甫": "杜甫", "苏轼": "苏轼", "曹操": "曹操",
    "唐诗": "唐诗", "宋词": "宋词", "论语": "论语", "史记": "史记",
}
SAMPLE_TOKENS = 3_000_000


def main():
    print(f"{'profile':16s}{'采样token':>12s}  " + "  ".join(KEYS))
    for name in TARGETS:
        v = P.get(name)
        if not v:
            print(f"{name:16s}  (不存在)")
            continue
        shards = v.get("shards") or []
        total = v.get("train_tokens") or 0
        if not shards:
            print(f"{name:16s}  无分片")
            continue
        #: 取前 N 个分片拼采样
        parts = []
        got = 0
        for sh in shards:
            p = pathlib.Path("/root/autodl-tmp/corpus-v20") / name / sh["file"]
            if not p.is_file():
                continue
            arr = np.fromfile(p, dtype=np.uint16)
            take = min(len(arr), SAMPLE_TOKENS - got)
            parts.append(arr[:take])
            got += take
            if got >= SAMPLE_TOKENS:
                break
        if not parts:
            print(f"{name:16s}  分片读不到")
            continue
        ids = np.concatenate(parts).astype(np.int32).tolist()
        text = TOK.decode(ids, skip_special_tokens=True)
        hits = {k: text.count(k) for k in KEYS}
        print(f"{name:16s}{got:>12,}  " + "  ".join(f"{hits[k]:>4d}" for k in KEYS))
        del text, ids


if __name__ == "__main__":
    main()
