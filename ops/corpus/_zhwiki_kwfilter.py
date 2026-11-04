"""在中文维基 parquet 里按「标题关键词」筛化学/物理/文明/神话，一次过完并分词。

为什么不再用维基分类 API
------------------------
分类递归要对每个子分类发请求，很快触发 429（实测 242 个响应后就开始失败）。
而 HF 版 parquet **本来就在本地**（1.38M 条 title+text），直接正则筛标题即可：
不请求网络、可复现、可调关键词。

三组关键词
----------
sci  化学 + 物理（v20 里化学是 0、物理 0.023B，这是最大空白）
civ  文明 / 神话 / 传说 / 失落大陆 / 考古遗址 / 博物馆（知识型，不做期刊）
lit  古典小说相关（四大名著/三言二拍，正文另从维基文库抓，这里只收评论与背景）

输出
----
/root/zhwiki_bins/<name>/... 与 <name>_state.json（含命中数、字符数、token 数、关键词统计）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from array import array
from collections import Counter

import numpy as np

WORK = pathlib.Path("/root/zhwiki")
OUTROOT = pathlib.Path("/root/zhwiki_bins")
FLUSH_TOKENS = 4_000_000
SHARD_TOKENS = 400_000_000

GROUPS = {
    "zhwiki_sci": [
        r"化学", r"元素", r"化合物", r"分子", r"原子", r"离子", r"酸碱", r"氧化",
        r"有机", r"无机", r"催化", r"聚合", r"溶液", r"化学键", r"反応",
        r"物理", r"力学", r"热力学", r"量子", r"电磁", r"光学", r"相对论",
        r"粒子", r"凝聚态", r"流体", r"声学", r"熵", r"辐射", r"半导体",
        r"超导", r"激光", r"核物理", r"光谱", r"引力", r"统计力学",
    ],
    "zhwiki_civ": [
        r"文明", r"神话", r"传说", r"失落", r"亚特兰蒂斯", r"姆大陆", r"雷姆利亚",
        r"古埃及", r"美索不达米亚", r"苏美尔", r"巴比伦", r"印度河", r"古希腊",
        r"古罗马", r"玛雅", r"阿兹特克", r"印加", r"波斯", r"青铜时代", r"铁器时代",
        r"考古", r"遗址", r"古墓", r"金字塔", r"神庙", r"陵墓", r"博物馆",
        r"文物", r"世界遗产", r"人类起源", r"石器时代", r"彩陶", r"玉器", r"青铜器",
    ],
    "zhwiki_lit": [
        r"紅樓夢", r"红楼梦", r"三國演義", r"三国演义", r"水滸傳", r"水浒传",
        r"西遊記", r"西游记", r"儒林外史", r"金瓶梅", r"三言二拍", r"醒世恆言",
        r"喻世明言", r"警世通言", r"拍案驚奇", r"封神演義", r"封神演义",
        r"東周列國志", r"东周列国志", r"章回小說", r"章回小说",
        r"唐詩", r"唐诗", r"宋詞", r"宋词", r"古文觀止", r"古文观止",
        r"論語", r"论语", r"史記", r"史记", r"資治通鑑", r"资治通鉴",
    ],
}


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--mode", default="title", choices=["title", "text"],
                    help="title=标题命中即可；text=正文里出现 ≥N 次关键词（能捞到《水》《氧》这类）")
    ap.add_argument("--min-hits", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a = ap.parse_args()

    pats = GROUPS[a.group]
    rx = re.compile("|".join(pats))
    say(f"{a.group}: {len(pats)} 个关键词")

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1

    out = OUTROOT / a.group
    out.mkdir(parents=True, exist_ok=True)
    st = {"group": a.group, "rows": 0, "matched": 0, "docs": 0,
          "chars": 0, "tokens": 0, "shard": 0, "shard_tokens": 0,
          "kw_stats": {}, "samples": []}
    kws = Counter()
    buf = {"a": array("H"), "fh": None}

    def flush(force=False):
        if len(buf["a"]) < FLUSH_TOKENS and not force:
            return
        if not buf["a"]:
            return
        if buf["fh"] is None:
            buf["fh"] = open(out / f"{a.group}-{st['shard']:03d}.bin", "ab")
        buf["fh"].write(np.frombuffer(buf["a"], dtype=np.uint16).tobytes())
        st["tokens"] += len(buf["a"])
        st["shard_tokens"] += len(buf["a"])
        buf["a"] = array("H")
        if st["shard_tokens"] >= SHARD_TOKENS:
            buf["fh"].close()
            buf["fh"] = None
            st["shard"] += 1
            st["shard_tokens"] = 0

    import pyarrow.parquet as pq
    t0 = time.time()
    for path in sorted(WORK.rglob("*.parquet")):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=a.batch, columns=["title", "text"]):
            d = batch.to_pydict()
            for title, text in zip(d["title"], d["text"]):
                st["rows"] += 1
                if not text or len(text) < a.min_chars:
                    continue
                if a.mode == "title":
                    m = rx.search(title)
                    if not m:
                        continue
                    kw = m.group(0)
                else:
                    #: 正文关键词密度：标题筛不到《水》《氧》《铁》这类条目
                    hit = rx.findall(text[:6000])
                    if len(hit) < a.min_hits:
                        continue
                    kw = hit[0]
                kws[kw] += 1
                st["matched"] += 1
                st["chars"] += len(text)
                buf["a"].append(eos)
                buf["a"].extend(tk.encode(text).ids)
                st["docs"] += 1
                if len(st["samples"]) < 12:
                    st["samples"].append(title)
                flush()
        say(f"  {path.name} · 行 {st['rows']:,} · 命中 {st['matched']:,} · "
            f"{st['tokens']/1e6:.1f}M token")

    flush(force=True)
    if buf["fh"]:
        buf["fh"].close()
    st["kw_stats"] = dict(kws.most_common(40))
    (out / f"{a.group}_state.json").write_text(
        json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    say("─" * 66)
    say(f"{a.group}: {st['matched']:,} 篇 · {st['chars']:,} 字 → {st['tokens']:,} token "
        f"· {(time.time()-t0)/60:.1f} 分钟")
    top = dict(kws.most_common(8))
    say(f"命中关键词 Top8: {top}")
    say(f"样例标题: {st['samples'][:6]}")


if __name__ == "__main__":
    main()
