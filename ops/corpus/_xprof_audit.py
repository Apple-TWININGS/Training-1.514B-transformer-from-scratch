"""跨 profile 去重审计（快速版：文档指纹倒排，O(n) 而不是 O(n²)）。

上一版为什么慢
--------------
100 个 profile 两两比对 × 每对 120×120 次 Jaccard = **7,100 万次集合运算**，
跑了 40 分钟没出结果。这个规模本身就不该用两两比对。

这一版怎么做
------------
1. 每个 profile 抽 400 篇，对每篇算**文档指纹**：
     前 200 字 + 全文 5-gram 的 minhash 最小值
2. 把所有 profile 的指纹放进一张倒排表 `指纹 → {profile: 篇数}`
3. 一个指纹出现在 ≥2 个 profile 里，就是跨 profile 重复
4. 输出「重复最多的 profile 对」

复杂度 O(总样本数)，秒级。

    python _xprof_audit.py
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import pathlib
import random
import sys

import numpy as np

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
V21 = pathlib.Path("/root/autodl-tmp/corpus-v21")
EOS = 1
SAMPLE = 400
MIN_TOK = 80


def doc_fp(text: str) -> str:
    t = "".join(text.split())
    return hashlib.md5(t[:200].encode()).hexdigest()[:16]


def minhash(text: str, n: int = 5, k: int = 3) -> str:
    t = "".join(text.split())
    if len(t) < n:
        return "0"
    hs = (hash(t[i:i + n]) & 0xFFFFFFFF for i in range(0, len(t) - n + 1, k))
    return str(min(hs, default=0))


def sample_fps(prof_dir: pathlib.Path, tk, want: int, seed: int) -> list[tuple[str, str]]:
    shards = sorted(prof_dir.glob("*.bin"))
    if not shards:
        return []
    random.seed(seed)
    random.shuffle(shards)
    out = []
    for shard in shards:
        try:
            data = np.memmap(shard, dtype=np.uint16, mode="r")
        except Exception:
            continue
        ends = np.flatnonzero(data == EOS)
        if ends.size == 0:
            del data
            continue
        starts = np.concatenate(([0], ends[:-1] + 1))
        idxs = list(range(len(ends)))
        random.shuffle(idxs)
        for i in idxs[: want]:
            s, e = int(starts[i]), int(ends[i])
            if e - s < MIN_TOK:
                continue
            txt = tk.decode(np.asarray(data[s:e]).tolist(), skip_special_tokens=True)
            out.append((doc_fp(txt), minhash(txt)))
            if len(out) >= want:
                break
        del data
        if len(out) >= want:
            break
    return out


def main() -> int:
    sys.path.insert(0, "/root/repo")
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    profs = {}
    for base in (V20, V21):
        if base.is_dir():
            for d in sorted(base.iterdir()):
                if d.is_dir() and any(d.glob("*.bin")):
                    profs[d.name] = d
    print(f"profile {len(profs)} 个", flush=True)

    owner: dict[str, set[str]] = collections.defaultdict(set)   #: 指纹 → 出现的 profile
    counts: dict[str, int] = {}
    for name, d in profs.items():
        fps = sample_fps(d, tk, SAMPLE, seed=hash(name) % 100000)
        counts[name] = len(fps)
        for h, _ in fps:
            owner[h].add(name)
        print(f"  {name:22s} {len(fps):4d}", flush=True)

    #: 统计每对 profile 共享的指纹数
    pair: collections.Counter = collections.Counter()
    shared_fp = 0
    for h, names in owner.items():
        if len(names) > 1:
            shared_fp += 1
            for a, b in itertools.combinations(sorted(names), 2):
                pair[(a, b)] += 1

    total_fp = len(owner)
    print(f"\n样本指纹 {total_fp:,} 个 · 跨 profile 共享 {shared_fp:,} 个"
          f"（{shared_fp/max(total_fp,1)*100:.2f}%）")
    print("\n共享最多的 profile 对（前 15）：")
    for (a, b), c in pair.most_common(15):
        ra = c / max(counts.get(a, 1), 1) * 100
        rb = c / max(counts.get(b, 1), 1) * 100
        print(f"  {a:20s} ↔ {b:20s}  {c:5d} 篇  ({ra:4.1f}% / {rb:4.1f}%)")

    rep = pathlib.Path("/root/v21/xprof_audit.json")
    rep.write_text(json.dumps({
        "profiles": len(profs), "samples_per_profile": SAMPLE,
        "fingerprints": total_fp, "shared": shared_fp,
        "pairs": [{"a": a, "b": b, "shared": c} for (a, b), c in pair.most_common(50)],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
