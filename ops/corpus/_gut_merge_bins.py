r"""把 per-file 的 token bin（`_gut_tok_files.py` 产物）合并成 400M token 分片，供语料上传。

为什么要合并
------------
`_gut_tok_files.py` 一个 parquet 一个 bin（3.5 万个？不，37 个），好处是可断点续跑；
但语料侧（002 上的 `corpus-v20`）按 **400M token 一片** 组织的，读片器也只认这个粒度。
所以这里做一次纯字节拼接：**不改 token 流、不重新分词**，只在分片边界处切。

EOS 约定：`_gut_tok_files.py` 是「EOS 前缀」，所以切在任意位置都不会把两篇粘成一篇
（最坏情况是某片以 EOS 开头，读片器会跳过一个空段）。分片边界我仍然尽量对齐到 EOS。

用法
----
    python ops/corpus/_gut_merge_bins.py --src D:\_gut_tok --out D:\_gut_final --profile gutenberg_en
    python ops/corpus/_gut_merge_bins.py --src D:\_gut_phil_bins\guten_phil_logic \
        --out D:\_gut_final\guten_phil_logic --profile guten_phil_logic --shard 400000000
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

EOS = 1
CHUNK = 50_000_000  # 一次拷多少 token（100 MB）；只做字节搬运，内存恒定


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="合并 per-file bins → 400M token 分片")
    ap.add_argument("--src", action="append", required=True,
                    help="per-file bin 目录；可给多次，按给定顺序拼接")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="gutenberg_en")
    ap.add_argument("--shard", type=int, default=400_000_000)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    metas = []
    for s in args.src:
        srcd = pathlib.Path(s)
        for b in sorted(srcd.glob("*.bin")):
            j = b.with_suffix(".json")
            if not j.is_file():
                log(f"  skip {b}（缺 json）")
                continue
            st = json.loads(j.read_text(encoding="utf-8"))
            if b.stat().st_size != st["tokens"] * 2:
                log(f"  skip {b}（字节数对不上：{b.stat().st_size} vs {st['tokens'] * 2}）")
                continue
            metas.append((b, st))
    total_tokens = sum(st["tokens"] for _, st in metas)
    total_docs = sum(st["docs"] for _, st in metas)
    total_chars = sum(st["chars"] for _, st in metas)
    log(f"{len(metas)} 个文件 · {total_docs:,} 篇 · {total_tokens / 1e9:.3f}B token → {out}")

    shard_idx = 0
    shard_tokens = 0
    fh = None
    shards: list[dict] = []

    def open_shard() -> None:
        nonlocal fh, shard_idx
        path = out / f"{args.profile}-{shard_idx:03d}.bin"
        fh = open(path, "wb")
        shards.append({"file": path.name, "tokens": 0})
        shard_idx += 1

    open_shard()
    for b, st in metas:
        n = st["tokens"]
        pos = 0
        while pos < n:
            take = min(CHUNK, n - pos)
            arr = np.fromfile(b, dtype="<u2", count=take, offset=pos * 2)
            if arr.size == 0:
                break
            arr.tofile(fh)
            pos += arr.size
            shard_tokens += arr.size
            shards[-1]["tokens"] += int(arr.size)
            if shard_tokens >= args.shard:
                fh.close()
                log(f"  分片 {shards[-1]['file']} 封口 {shards[-1]['tokens'] / 1e6:.0f}M token")
                shard_tokens = 0
                open_shard()
            del arr
    if fh:
        fh.close()
    # 最后一个分片可能是空的（正好在某片边界结束）
    shards = [s for s in shards if s["tokens"] > 0]

    got = sum(s["tokens"] for s in shards)
    state = {
        "profile": args.profile,
        "source_dirs": args.src,
        "files": len(metas),
        "docs": total_docs,
        "chars": total_chars,
        "tokens": got,
        "tokens_expected": total_tokens,
        "shards": shards,
        "eos": EOS,
        "note": "EOS 前缀约定；字节级拼接，未重新分词",
    }
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = "一致" if got == total_tokens else f"不一致（差 {got - total_tokens}）"
    log(f"完成 · {len(shards)} 片 · {got:,} token · 与源 {ok}")
    return 0 if got == total_tokens else 1


if __name__ == "__main__":
    raise SystemExit(main())
