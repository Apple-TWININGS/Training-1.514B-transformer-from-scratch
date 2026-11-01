"""查两个缺口。

## 缺口 1：**profile 内部**的近重复（从没查过）

我的去重覆盖了「跨 profile 近重复」（MinHash）和「profile 内逐字重复」（精确哈希），
但**没查过「同一个 profile 内部，近似但不逐字相同」的重复**。

为什么重要：单个 profile 动辄 1B token。里面有「同一篇文章改几个字」
（SEO 站、论文重复投稿、GitHub fork），精确哈希抓不到，跨集比对也抓不到。

**判据**：在同一个 profile 里随机抽 N 篇，统计「有 ≥1 个近重复邻居（Jaccard≥0.8）的文档占比」。
>15% ⇒ 该 profile 内部有大量近似重复，需要在 profile 内先去重。

## 缺口 2：**还没进 corpus-v5 的原始语料**

  · `corpus-65k` 里 27 个没参与过滤的 profile（含 `zh` 7.0B、`law`、`math_merged` 954M…）
  · `corpus-md`（MNBVC 子集 172M，结构是 jsonl.gz）

对它们量：篇幅、篇内重复、以及（对 bin）profile 内近重复。
**只测量，不改动、不加入语料。**
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import random
import re

SHINGLE = 5
SIG = 64
N_DOC = 150
THRESH = 0.8
T = pathlib.Path("/root/autodl-tmp")


def rep(t: str) -> str:
    return re.sub(r"\s+", "", t)


def minhash(t: str) -> tuple[int, ...]:
    n = rep(t)
    if len(n) < SHINGLE * 2:
        return ()
    hs = []
    for i in range(len(n) - SHINGLE + 1):
        h = hashlib.blake2b(n[i:i + SHINGLE].encode("utf-8"), digest_size=8).digest()
        hs.append(int.from_bytes(h, "little"))
    hs.sort()
    return tuple(hs[:SIG]) if len(hs) >= SIG else tuple(hs) + (0,) * (SIG - len(hs))


def jac(a, b) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def within_dup_ratio(sigs: list[tuple[int, ...]]) -> tuple[float, int]:
    """返回 (有近重复邻居的文档占比, 参与比较的文档数)。"""
    if len(sigs) < 10:
        return 0.0, len(sigs)
    buckets: dict[int, list[int]] = {}
    for i, s in enumerate(sigs):
        buckets.setdefault(s[0] >> 58, []).append(i)
    hit = set()
    for i, sa in enumerate(sigs):
        for j in buckets.get(sa[0] >> 58, ()):
            if j <= i:
                continue
            if jac(sa, sigs[j]) >= THRESH:
                hit.add(i)
                hit.add(j)
    return len(hit) / len(sigs), len(sigs)


def sample_from_bin(p: pathlib.Path, tok, n: int = N_DOC) -> list[str]:
    """从 bin 里**随机位置**抽 n 篇（避免只看开头）。"""
    import numpy as np
    try:
        arr = np.memmap(p, dtype=np.uint16, mode="r")
    except Exception:  # noqa: BLE001
        return []
    total = len(arr)
    if total < 100_000:
        return []
    rng = random.Random(42)
    out: list[str] = []
    tries = 0
    while len(out) < n and tries < n * 40:
        tries += 1
        off = rng.randrange(0, max(1, total - 40_000))
        chunk = np.asarray(arr[off: off + 40_000], dtype=np.int64)
        #: 跳到第一个 EOS 之后（避免切到半篇）
        pos = np.where(chunk == 1)[0]
        if len(pos) < 3:
            continue
        s = pos[0] + 1
        e = pos[min(3, len(pos) - 1)]
        ids = chunk[s:e]
        if len(ids) < 20:
            continue
        out.append(tok.decode(ids.tolist()))
    return out


def main() -> int:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(T / "tokenizer65k" / "tokenizer.json"))

    #: ══════════════ 缺口 1：corpus-v5 的每个 profile 内部 ══════════════
    print("=" * 92)
    print("缺口 1 · **profile 内部**近重复（Jaccard≥0.8，随机抽 %d 篇）" % N_DOC)
    print("=" * 92)
    man = json.loads((T / "corpus-v5" / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for name, info in man["profiles"].items():
        d = T / "corpus-v5" / name
        bins = [b for b in sorted(d.glob("*.bin")) if b.exists()]
        if not bins:
            continue
        docs: list[str] = []
        for b in bins:
            docs += sample_from_bin(b, tok, max(20, N_DOC // len(bins)))
            if len(docs) >= N_DOC:
                break
        sigs = [s for s in (minhash(x) for x in docs[:N_DOC]) if s]
        ratio, n = within_dup_ratio(sigs)
        rows.append((ratio, name, n, info["train_tokens"]))
    rows.sort(reverse=True)
    print(f"  {'profile':18s} {'token':>8s} {'样本':>5s} {'内部近重复':>10s}")
    bad = []
    for ratio, name, n, toks in rows:
        flag = "🚨" if ratio > 0.15 else ("⚠️" if ratio > 0.05 else "  ")
        print(f"  {flag} {name:18s} {toks/1e9:7.3f}B {n:5d} {ratio*100:9.1f}%")
        if ratio > 0.15:
            bad.append((name, ratio, toks))
    print()
    if bad:
        tot = sum(t for _, _, t in bad)
        print(f"  **{len(bad)} 个 profile 内部近重复 >15%，合计 {tot/1e9:.3f}B token**")
        for name, ratio, toks in bad:
            print(f"    {name:18s} {ratio*100:5.1f}% · {toks/1e9:.3f}B")
    else:
        print("  ✅ 没有 profile 内部近重复超过 15%")

    #: ══════════════ 缺口 2a：corpus-65k 里没参与过滤的 profile ══════════════
    print()
    print("=" * 92)
    print("缺口 2a · `corpus-65k` 未参与过滤的 profile")
    print("=" * 92)
    used = set(man["profiles"])
    c65 = T / "corpus-65k"
    rest = [d for d in sorted(c65.iterdir())
            if d.is_dir() and d.name not in used and any(d.glob("*.bin"))]
    print(f"  共 {len(rest)} 个")
    for d in rest:
        bins = sorted(d.glob("*.bin"))
        toks = sum(b.stat().st_size for b in bins) // 2
        docs = sample_from_bin(bins[0], tok, 80)
        sigs = [s for s in (minhash(x) for x in docs) if s]
        ratio, n = within_dup_ratio(sigs)
        flag = "🚨" if ratio > 0.15 else ("⚠️" if ratio > 0.05 else "  ")
        print(f"  {flag} {d.name:16s} {toks/1e9:7.3f}B  {len(bins):2d} bin  "
              f"内部近重复 {ratio*100:5.1f}%")

    #: ══════════════ 缺口 2b：corpus-md（jsonl.gz，未清洗）══════════════
    print()
    print("=" * 92)
    print("缺口 2b · `corpus-md`（MNBVC 子集，jsonl.gz，从未清洗）")
    print("=" * 92)
    md = T / "corpus-md"
    if md.is_dir():
        for d in sorted(md.iterdir()):
            if not d.is_dir():
                continue
            files = sorted(d.glob("*.jsonl.gz"))
            sz = sum(f.stat().st_size for f in files) / 2 ** 20
            texts: list[str] = []
            for f in files[:2]:
                try:
                    with gzip.open(f, "rt", encoding="utf-8", errors="replace") as g:
                        for i, line in enumerate(g):
                            if i > 300 or len(texts) >= 80:
                                break
                            try:
                                o = json.loads(line)
                            except Exception:  # noqa: BLE001
                                continue
                            ps = [str((p or {}).get("内容") or "")
                                  for p in (o.get("段落") or [])]
                            t = "\n".join(x for x in ps if x)
                            if len(t) > 100:
                                texts.append(t)
                except Exception:  # noqa: BLE001
                    continue
            sigs = [s for s in (minhash(x) for x in texts) if s]
            ratio, n = within_dup_ratio(sigs)
            flag = "🚨" if ratio > 0.15 else ("⚠️" if ratio > 0.05 else "  ")
            print(f"  {flag} {d.name:14s} {sz:7.0f} MB  {len(files):2d} 文件  "
                  f"内部近重复 {ratio*100:5.1f}%（{n} 篇样本）")
    else:
        print("  （没有 corpus-md）")

    print()
    print("=" * 92)
    print("**只测量，没有改动任何语料。**")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
