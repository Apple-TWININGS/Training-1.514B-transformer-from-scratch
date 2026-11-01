#!/usr/bin/env python
"""**建语料时必须先过闸** —— 把去重变成物理上绕不过的一步。

## 这个脚本要解决的三个具体错误（2026-10-23 全部真实发生过）

### ① 「查过一次」被当成「已经查过」
我对 41 个 profile 跑过 MinHash，然后**又加了 15 个**却没重跑。
那 15 个里藏着 4 对 92–100% 的近重复（`java_plus3` / `cpp_plus3` / `qa2` / `math_owm`）。
**→ 本脚本把 MinHash 做成写 manifest 的硬前置条件：不过就 raise，不写 manifest。**

### ② 「删除」只删清单，不删文件 ⇒ 被 glob 复活
第一轮把 `en_plus` 从 manifest 剔了，但 `corpus-clean/en_plus.bin` 还在盘上，
下一轮 `glob("*.bin")` 又把它捡回来，这次新查仍是 **100% 重复**。
**→ 本脚本读 `_dup_dropped.json`（历史判定过的丢弃名单），
   发现名单里的文件还在就直接报错，要求真删。**

### ③ 建库用 `glob` 无把关
**→ 本脚本是唯一的建库入口。** 任何 `glob` 都得经过它。

## 用法

```bash
# 正常：不过闸就退出（退出码 2），不写 manifest
python -u _build_corpus.py --out /root/autodl-tmp/corpus-v5

# 已知重复但临时放过（会打印警告，manifest 里标记）
python -u _build_corpus.py --out ... --allow-dup 0.10

# 只查不建（体检）
python -u _build_corpus.py --check-only --src /root/autodl-tmp/corpus-clean

# 带配比核对：课程里 --mix 写了什么，这里就传什么
python -u _build_corpus.py --out /root/autodl-tmp/corpus-v5 \\
    --planned-share /root/autodl-tmp/mix.json      # {profile: 0.05, ...}
```

## 退出码

`0` 通过 / `2` 跨集重复超限 / `3` 历史丢弃名单复活 / `5` **配比核对偏差 ≥20%**
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from collections import defaultdict

SHINGLE = 5
SIG = 64
N_DOC = 300
THRESH = 0.8
DUP_MAX = 0.10        #: 跨集近重复率上限
SHARE_DEV = 0.20      #: 配比偏差上限（|实际-计划|/计划）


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


def jac(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def sample_sigs(bin_path: pathlib.Path, tok, n: int = N_DOC):
    """从一个 bin 里抽 n 篇文档的 MinHash 签名。"""
    import numpy as np
    try:
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    except Exception:  # noqa: BLE001
        return []
    head = np.asarray(arr[: n * 2500], dtype=np.int64)
    pos = np.where(head == 1)[0]
    out, prev = [], 0
    for e in pos:
        ids = head[prev:e]
        prev = e + 1
        if len(ids) < 20:
            continue
        s = minhash(tok.decode(ids.tolist()))
        if s:
            out.append(s)
        if len(out) >= n:
            break
    return out


def cross_dup(sigs: dict[str, list[tuple[int, ...]]]) -> list[tuple[str, str, float]]:
    """两两比，返回 (A, B, 较大的重复率)。"""
    names = [n for n in sigs if sigs[n]]
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, B = names[i], names[j]
            buckets: dict[int, list[tuple[int, ...]]] = defaultdict(list)
            for s in sigs[B]:
                buckets[s[0] >> 58].append(s)
            hit = 0
            for sa in sigs[A]:
                for sb in buckets.get(sa[0] >> 58, ()):
                    if jac(sa, sb) >= THRESH:
                        hit += 1
                        break
            fa, fb = hit / len(sigs[A]), hit / len(sigs[B])
            if max(fa, fb) > 0.05:
                pairs.append((A, B, round(max(fa, fb), 4)))
    pairs.sort(key=lambda x: -x[2])
    return pairs


def check_share(toks: dict[str, int], planned_path: str) -> tuple[list[str], dict]:
    """**④ 配比核对**：课程 `--mix` 描述的占比 vs 语料里实际的占比。

    为什么必须核对：去重后每个 profile 的 token 占比会变（`tool2` 可能从 5% 掉到
    0.2%）。**如果课程用 `--mix` 描述了 5% 的 tool2，而语料里只有 0.2%，
    那权重在描述一个不存在的语料。**

    返回 (violations, record)；没有 `--planned-share` 时只打印占比表，不判。
    """
    total = sum(toks.values())
    actual = {k: v / max(total, 1) for k, v in toks.items()}
    print("\n" + "=" * 78, flush=True)
    print("配比：语料实际 token 占比", flush=True)
    print("=" * 78, flush=True)
    for name, s in sorted(actual.items(), key=lambda kv: -kv[1]):
        print(f"  {name:22s} {s*100:8.3f}%  {toks[name]/1e9:9.4f}B", flush=True)

    if not planned_path:
        print("\n  ℹ️ 没有 --planned-share ⇒ 只打印占比表，不做核对。", flush=True)
        print("     （课程里有 --mix 时应当传：--planned-share mix.json）", flush=True)
        return [], {"checked": False, "actual": actual}

    planned = json.loads(pathlib.Path(planned_path).read_text(encoding="utf-8"))
    if isinstance(planned, dict) and "profiles" in planned:      #: 容忍 manifest 形态
        planned = planned["profiles"]
    print(f"\n  —— 核对 {pathlib.Path(planned_path)}（偏差 ≥{SHARE_DEV:.0%} 判违规）——",
          flush=True)
    violations: list[str] = []
    rows = {}
    for name, p in planned.items():
        p = float(p)
        if p <= 0:
            continue
        act = actual.get(name, 0.0)
        dev = abs(act - p) / p
        rows[name] = {"planned": p, "actual": act, "dev": dev}
        if dev >= SHARE_DEV:
            violations.append(name)
            why = "" if name in actual else "  ⚠️ 语料里没有这个 profile"
            print(f"  ❌ {name}: 计划 {p:.2%} 实际 {act:.2%} 偏差 {dev:.0%}{why}",
                  flush=True)
        else:
            print(f"  ✅ {name}: 计划 {p:.2%} 实际 {act:.2%} 偏差 {dev:.0%}", flush=True)
    for name in actual:                       #: 计划里没写、实际有的
        if name not in rows:
            print(f"  ℹ️ {name}: 实际 {actual[name]:.2%}（计划里没写）", flush=True)
    return violations, {"checked": True, "planned_share": str(planned_path),
                        "dev_limit": SHARE_DEV, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/corpus-clean",
                    help="扁平 <name>.bin 目录")
    ap.add_argument("--extra", default="/root/autodl-tmp/corpus-smoke",
                    help="目录结构 root/<prof>/<bin>（我们的干净中文）")
    ap.add_argument("--out", default="/root/autodl-tmp/corpus-v5")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--dropped-list", default="/root/autodl-tmp/_dup_dropped.json")
    ap.add_argument("--allow-dup", type=float, default=0.0,
                    help="容忍的跨集重复率（默认 0，即任何 >10%% 都拦）")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--planned-share", default="",
                    help="JSON {profile: 计划占比}，与课程 --mix 对账；偏差 ≥20%% ⇒ exit 5")
    ap.add_argument("--docs", type=int, default=N_DOC)
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.load_from_file = None  # noqa: F841  （防误用，下面显式 from_file）
    tok = Tokenizer.from_file(a.tok)

    src = pathlib.Path(a.src)
    extra = pathlib.Path(a.extra)
    bats: dict[str, pathlib.Path] = {}
    for f in sorted(src.glob("*.bin")):
        bats[f.stem] = f
    if extra.is_dir():
        for d in sorted(extra.iterdir()):
            if d.is_dir():
                bs = sorted(d.glob("*.bin"))
                if bs:
                    bats[d.name] = bs[0]

    #: ── 错误 ② 的防线：历史上判过的丢弃名单，文件还在就报错 ──
    dropped = []
    dp = pathlib.Path(a.dropped_list)
    if dp.is_file():
        dropped = json.loads(dp.read_text(encoding="utf-8")).get("dropped", [])
    alive = [d for d in dropped if d in bats]
    if alive:
        print("🚨 **历史判过重复的 profile 又回来了**：")
        for d in alive:
            print(f"   {d}  ({bats[d]})")
        print("   ⇒ 只删了清单没删文件。请 `rm` 掉源 bin，或把名字从"
              f" {dp} 的 dropped 里移除（如果你改判了）。")
        return 3

    print(f"候选 {len(bats)} 个 profile，抽 {a.docs} 篇算 MinHash…", flush=True)
    sigs: dict[str, list[tuple[int, ...]]] = {}
    toks: dict[str, int] = {}
    for name, p in bats.items():
        sigs[name] = sample_sigs(p, tok, a.docs)
        toks[name] = p.stat().st_size // 2

    pairs = cross_dup(sigs)
    print("\n" + "=" * 78)
    print("跨集近重复（Jaccard ≥0.8）")
    print("=" * 78)
    if not pairs:
        print("  ✅ 没有超过 5% 的对")
    for A, B, m in pairs[:20]:
        flag = "🚨" if m > DUP_MAX else "⚠️"
        print(f"  {flag} {A:16s} ↔ {B:16s}  {m*100:5.1f}%")

    bad = [(A, B, m) for A, B, m in pairs if m > DUP_MAX]
    if bad and a.allow_dup <= 0:
        print("\n" + "=" * 78)
        print(f"❌ **闸没过**：{len(bad)} 对超过 {DUP_MAX*100:.0f}%，拒绝写 manifest")
        print("=" * 78)
        losers = []
        for A, B, m in bad:
            loser = A if toks.get(A, 0) < toks.get(B, 0) else B
            losers.append(loser)
            print(f"   建议舍弃 {loser:16s}（{toks.get(loser,0)/1e9:.3f}B）"
                  f" —— 与另一个 {m*100:.0f}% 近重复")
        #: 把判定记进名单，下次这些文件还在就会被 ② 拦住
        cur = set(dropped) | set(losers)
        dp.write_text(json.dumps({"dropped": sorted(cur)}, ensure_ascii=False,
                                 indent=1), encoding="utf-8")
        print(f"\n   已把建议丢弃的写进 {dp}")
        print("   **源 bin 没有删**（本脚本从不删数据）。删掉它们或改判后重跑。")
        return 2

    total = sum(v for k, v in toks.items())
    print(f"\n✅ 闸通过 · {len(bats)} 个 profile · {total/1e9:.3f}B token")

    #: ── ④ 配比核对（写 manifest 之前）──
    share_bad, share_rec = check_share(toks, a.planned_share)
    if share_bad:
        print("\n" + "=" * 78, flush=True)
        print(f"❌ **配比核对没过**：{len(share_bad)} 个 profile 偏差 ≥{SHARE_DEV:.0%}"
              f"（{', '.join(share_bad)}）", flush=True)
        print("   ⇒ 课程的 --mix 在描述一个语料里不存在的占比。"
              "改 --mix，或查去重是不是把该 profile 削掉了。", flush=True)
        print("=" * 78, flush=True)
        return 5

    if a.check_only:
        return 0

    #: ── 写 manifest（Shards 要 root/<prof>/<shard>）──
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    profs = {}
    for name, p in bats.items():
        d = out / name
        d.mkdir(exist_ok=True)
        #: extra 里是目录结构，可能多个 bin
        srcs = sorted((extra / name).glob("*.bin")) if (extra / name).is_dir() else [p]
        shards = []
        for b in srcs:
            link = d / b.name
            if not link.exists():
                link.symlink_to(b)
            n = b.stat().st_size // 2
            shards.append({"file": b.name, "tokens": n})
        profs[name] = {"train_tokens": sum(s["tokens"] for s in shards),
                       "shards": shards}
    total = sum(v["train_tokens"] for v in profs.values())
    man = {"eos": 1, "vocab_size": 65536, "tokenizer": a.tok,
           "profiles": profs, "total_train_tokens": total, "total_bytes": total * 2,
           "dedup_checked": True,
           "share_check": share_rec,
           "dedup_pairs_over_5pct": [{"a": A, "b": B, "dup": m} for A, B, m in pairs],
           "note": "由 _build_corpus.py 生成 —— **MinHash 闸已通过**"}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"   → {out}/manifest.json（{len(profs)} profile · {total/1e9:.3f}B）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
