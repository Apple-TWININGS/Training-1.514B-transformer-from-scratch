"""决定性检测：v20 里到底是「小说正文」还是「关于小说的讨论」。

判据：搜典籍里独有的**原文片段**与回目格式
· 红楼梦开篇「此开卷第一回也」「满纸荒唐言」
· 西游记回目「灵根育孕源流出」「心性修持大道生」
· 水浒「洪太尉误走妖魔」
· 三国「话说天下大势，分久必合」
· 回目格式「第X回」出现密度
· 金庸原文「飞雪连天射白鹿」是楹联（书名），原文片段用「他妈的」不靠谱，
  改用稳定短语「郭靖」「黄蓉」「令狐冲」「韦小宝」——但人物名在评论里也有，
  所以同时看「第X回」与人均密度
"""
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

MAN = pathlib.Path("/root/autodl-tmp/corpus-v20/manifest.json")
TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
P = json.loads(MAN.read_text())["profiles"]

PHRASES = {
    "红楼开篇": "此开卷第一回也",
    "红楼诗": "满纸荒唐言",
    "西游回目": "灵根育孕源流出",
    "水浒回目": "洪太尉误走妖魔",
    "三国开篇": "话说天下大势",
    "第X回": "第",
    "回字": "回",
    "郭靖": "郭靖",
    "令狐冲": "令狐冲",
    "韦小宝": "韦小宝",
    "小李飞刀": "小李飞刀",
    "楚留香": "楚留香",
}
TARGETS = ["ic2_lit", "public_domain", "novel", "md_book"]
N = 4_000_000


def main():
    #: 「第X回」用正则统计
    import re
    hdr = re.compile(r"第[一二三四五六七八九十百零〇0-9]{1,4}回")
    for name in TARGETS:
        v = P.get(name)
        if not v:
            continue
        parts, got = [], 0
        for sh in v.get("shards") or []:
            p = pathlib.Path("/root/autodl-tmp/corpus-v20") / name / sh["file"]
            if not p.is_file():
                continue
            arr = np.fromfile(p, dtype=np.uint16)
            take = min(len(arr), N - got)
            parts.append(arr[:take])
            got += take
            if got >= N:
                break
        if not parts:
            continue
        text = TOK.decode(np.concatenate(parts).astype(np.int32).tolist(),
                          skip_special_tokens=True)
        counts = {k: text.count(k) for k in PHRASES if k not in ("第", "回")}
        n_hui = len(hdr.findall(text))
        print(f"\n{name} · 采样 {got/1e6:.1f}M token · 「第X回」{n_hui:,} 处")
        for k, c in counts.items():
            print(f"   {k:10s} {c:>5d}")
        del text


if __name__ == "__main__":
    main()
