"""从中文维基 parquet 里筛出指定标题的文章，分词后写成 token bin。

为什么靠标题清单而不是分类
--------------------------
HF 版 parquet 只有 `id/url/title/text`，**没有分类信息**。所以要先用维基 API 的
deepcat 把「历史/地理/考古」的标题捞出来（子智能体已做），这里按标题集合过滤。

002 限制：2 GiB 内存 → 逐个 row group 流式读，绝不全量加载。

用法
----
    python _zhwiki_filter.py --titles /root/titles.txt --out /root/zhwiki_bins --name zhwiki_histgeo
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from array import array

import numpy as np

WORK = pathlib.Path("/root/zhwiki")
SHARD_TOKENS = 500_000_000
FLUSH_TOKENS = 8_000_000


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", required=True)
    ap.add_argument("--out", default="/root/zhwiki_bins")
    ap.add_argument("--name", default="zhwiki_histgeo")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--min-chars", type=int, default=200)
    a = ap.parse_args()

    titles = {ln.strip() for ln in pathlib.Path(a.titles).read_text(encoding="utf-8").splitlines()
              if ln.strip()}
    say(f"目标标题 {len(titles):,} 条")

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state_p = out / f"{a.name}_state.json"
    st = {"tokens": 0, "docs": 0, "chars": 0, "matched": 0, "shard": 0, "shard_tokens": 0,
          "seen_rows": 0}

    import pyarrow.parquet as pq
    buf = {"a": array("H"), "fh": None}

    def cur_path():
        return out / f"{a.name}-{st['shard']:03d}.bin"

    def flush(force=False):
        if len(buf["a"]) < FLUSH_TOKENS and not force:
            return
        if not buf["a"]:
            return
        if buf["fh"] is None:
            buf["fh"] = open(cur_path(), "ab")
        arr = np.frombuffer(buf["a"], dtype=np.uint16)
        buf["fh"].write(arr.tobytes())
        st["tokens"] += int(len(arr))
        st["shard_tokens"] += int(len(arr))
        buf["a"] = array("H")
        if st["shard_tokens"] >= SHARD_TOKENS:
            buf["fh"].close()
            buf["fh"] = None
            st["shard"] += 1
            st["shard_tokens"] = 0

    t0 = time.time()
    for pf_path in sorted(WORK.rglob("*.parquet")):
        pf = pq.ParquetFile(pf_path)
        say(f"读 {pf_path.name} · {pf.metadata.num_rows:,} 行 · "
            f"{pf.metadata.num_row_groups} 行组")
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["title", "text"]).to_pydict()
            for title, text in zip(t["title"], t["text"]):
                st["seen_rows"] += 1
                if title not in titles:
                    continue
                if not text or len(text) < a.min_chars:
                    continue
                st["matched"] += 1
                st["chars"] += len(text)
                buf["a"].append(eos)
                buf["a"].extend(tk.encode(text).ids)
                st["docs"] += 1
                flush()
            if rg % 20 == 0:
                say(f"  行组 {rg+1}/{pf.metadata.num_row_groups} · 已匹配 {st['matched']:,} 篇 · "
                    f"{st['tokens']/1e6:.1f}M token")
        del pf

    flush(force=True)
    if buf["fh"]:
        buf["fh"].close()
    state_p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    say("─" * 70)
    say(f"扫描 {st['seen_rows']:,} 行 · 命中 {st['matched']:,} 篇 · "
        f"{st['chars']:,} 字 → {st['tokens']:,} token")
    say(f"输出 {out} · 用时 {(time.time()-t0)/60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
