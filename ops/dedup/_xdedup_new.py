"""新 profile 之间的篇级精确去重（v21 第一道闸）。

为什么必须先做这一步
--------------------
`zhwiki_histgeo` / `zhwiki_sci` / `zhwiki_civ` 都是**同一份中文维基 dump**
按不同关键词筛出来的：一篇《故宫》既可能命中 histgeo（历史地理）也可能命中 civ
（文博考古）。三个 profile 各自内部干净，合到 v21 里却是重复数据 —— 而这正是
「模型复读」最直接的来源（v20 之前踩过：旧语料 8-gram 复读 21.5%）。

做法
----
同一个 bin 里的文档用 EOS 切开（这些 profile 是 **EOS 作前缀**：
`EOS ids… EOS ids…`，所以第一段是空串），每篇算 blake2b-64 全篇哈希，
跨 profile 比哈希。只报重复，不改文件 —— 要删的话按输出的 `dup` 清单另跑裁剪。

用法
----
    python ops/dedup/_xdedup_new.py --profile zhwiki_sci=<HOME>/zhwiki_bins/zhwiki_sci \
        --profile zhwiki_civ=<HOME>/zhwiki_bins/zhwiki_civ --json <HOME>/xdedup_new.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time

import numpy as np

EOS = 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def iter_docs(path: pathlib.Path):
    """流式产出每篇的 bytes（不含开头的 EOS）。"""
    carry = np.zeros(0, dtype=np.uint16)
    with open(path, "rb") as f:
        while True:
            buf = f.read(32 << 20)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            data = np.concatenate([carry, a]) if len(carry) else a
            eos = np.flatnonzero(data == EOS)
            if eos.size == 0:
                carry = data.copy()
                continue
            start = 0
            for e in eos:
                seg = data[start:e]
                if seg.size:
                    yield seg.tobytes()
                start = e + 1
            carry = data[start:].copy()
    if carry.size:
        yield carry.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="append", required=True, help="名字=目录")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    seen: dict[bytes, tuple[str, int]] = {}
    out = {"profiles": {}, "dups": [], "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for spec in a.profile:
        name, src = spec.split("=", 1)
        d = pathlib.Path(src)
        n = dup = 0
        dup_tokens = 0
        for b in sorted(d.glob("*.bin")):
            for doc in iter_docs(b):
                n += 1
                h = hashlib.blake2b(doc, digest_size=8).digest()
                hit = seen.get(h)
                if hit is None:
                    seen[h] = (name, n)
                    continue
                dup += 1
                dup_tokens += len(doc) // 2 + 1
                if len(out["dups"]) < 200:
                    out["dups"].append({"profile": name, "doc": n, "tokens": len(doc) // 2 + 1,
                                        "first": f"{hit[0]}#{hit[1]}"})
        out["profiles"][name] = {"docs": n, "dup": dup, "dup_tokens": dup_tokens}
        say(f"  {name:18s} {n:9,d} 篇 · 重复 {dup:7,d} 篇（{dup_tokens:,} token）")
    total_docs = sum(v["docs"] for v in out["profiles"].values())
    total_dup = sum(v["dup"] for v in out["profiles"].values())
    out["total_docs"] = total_docs
    out["total_dup"] = total_dup
    say(f"合计 {total_docs:,} 篇 · 跨 profile 重复 {total_dup:,} 篇 "
        f"({total_dup/total_docs*100 if total_docs else 0:.2f}%)")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        say(f"报告 → {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
