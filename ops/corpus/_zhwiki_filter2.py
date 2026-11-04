"""从中文维基 parquet 里筛出历史/地理/考古与文博两组，分词后落 bin（002 上跑）。

按子智能体给的 pull spec
------------------------
· 必须 `iter_batches` 流式读（read_table 解压后 25GB，2GiB 机器会 OOM）
· 标题清单两条：histgeo（305,626 行）/ wenbo（41,491 行）
· 预期 token：histgeo 0.20–0.24B、wenbo 0.023–0.028B

用法
----
    python _zhwiki_filter2.py --titles /root/histgeo.txt --name zhwiki_histgeo
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from array import array

import numpy as np

WORK = pathlib.Path("/root/zhwiki")
OUTROOT = pathlib.Path("/root/zhwiki_bins")
SHARD_TOKENS = 500_000_000
FLUSH_TOKENS = 4_000_000        #: 002 内存紧，小一点


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--batch", type=int, default=2000)
    a = ap.parse_args()

    titles = {ln.strip() for ln in pathlib.Path(a.titles).read_text(encoding="utf-8").splitlines()
              if ln.strip()}
    say(f"{a.name}: 目标标题 {len(titles):,} 条")

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1

    out = OUTROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    state = {"name": a.name, "titles": len(titles), "rows": 0, "matched": 0,
             "docs": 0, "chars": 0, "tokens": 0, "shard": 0, "shard_tokens": 0}
    buf = {"a": array("H"), "fh": None}

    def flush(force=False):
        if len(buf["a"]) < FLUSH_TOKENS and not force:
            return
        if not buf["a"]:
            return
        if buf["fh"] is None:
            buf["fh"] = open(out / f"{a.name}-{state['shard']:03d}.bin", "ab")
        arr = np.frombuffer(buf["a"], dtype=np.uint16)
        buf["fh"].write(arr.tobytes())
        state["tokens"] += int(len(arr))
        state["shard_tokens"] += int(len(arr))
        buf["a"] = array("H")
        if state["shard_tokens"] >= SHARD_TOKENS:
            buf["fh"].close()
            buf["fh"] = None
            state["shard"] += 1
            state["shard_tokens"] = 0

    import pyarrow.parquet as pq
    t0 = time.time()
    files = sorted(WORK.rglob("*.parquet"))
    say(f"{len(files)} 个 parquet")
    for fi, path in enumerate(files, 1):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=a.batch, columns=["title", "text"]):
            t = batch.to_pydict()
            for title, text in zip(t["title"], t["text"]):
                state["rows"] += 1
                if title not in titles or not text or len(text) < a.min_chars:
                    continue
                state["matched"] += 1
                state["chars"] += len(text)
                buf["a"].append(eos)
                buf["a"].extend(tk.encode(text).ids)
                state["docs"] += 1
                flush()
        say(f"  [{fi}/{len(files)}] {path.name} · 已匹配 {state['matched']:,} 篇 · "
            f"{state['tokens']/1e6:.1f}M token · {(time.time()-t0)/60:.1f} min")
        del pf

    flush(force=True)
    if buf["fh"]:
        buf["fh"].close()
    (out / f"{a.name}_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    say("─" * 70)
    say(f"扫描 {state['rows']:,} 行 · 命中 {state['matched']:,} 篇（{state['matched']/max(1,state['rows'])*100:.1f}%）"
        f" · {state['chars']:,} 字 → {state['tokens']:,} token")
    say(f"输出 {out} · 用时 {(time.time()-t0)/60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
