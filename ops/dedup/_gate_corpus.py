#!/usr/bin/env python
"""**语料闸** —— 不合格的域不许进训练。三项检查，全部可复现。

## 三项判据（用户口径）

### ① 4-gram 重复率（**分文体**）

| 文体 | 阈值 | 为什么 |
|---|---|---|
| 中文散文 | ≤12% | 正常散文 0–3%；模板/SEO 页 27–43% |
| 英文 | ≤25% | 英文单词长，字符 4-gram 天生更容易重复（实测正常英文 ~15%） |
| 代码 | 不用此指标 | 代码里 `    `、`return`、`);` 天生反复出现（实测 65–72%），改看行结构 |
| 数学 | 不用此指标 | 公式符号天生重复（实测 ~55%），改看推理标记 |

⚠️ **这是今天最大的教训**：第一版拿中文的 12% 去量代码和英文，差点把 5.08B 代码 + 2B 英文全砍掉。

### ② 句长离散度（std / mean）

套话文、AI 腔、模板页的**句长过于均匀**（离散度低）；真人写作方差大。
判据：`disp < 0.45` ⇒ 疑似模板化，警告。

### ③ 跨集 5-gram 相似度（MinHash）—— 抓「改写版」

精确哈希只能抓**逐字相同**。但 `en_plus` / `en_plus3` 这种「重新过滤的同一批文本」
或 `qa` / `qa2` 这种「同一批问答换个模板」，逐字不会完全相同。

做法：每篇文档取 5-gram shingle 的 **64 元素 MinHash 签名**，
两篇文档签名相同元素比例 ≥0.8 ⇒ 判为近重复。
再统计「A 集里有多大比例的文档在 B 集里有近重复」。
判据：**跨集近重复 >10% ⇒ 两个集只能留一个**（留 token 多的那个）。

## 产出

`_gate_corpus.json`：每域的三项指标 + 判定 + 建议保留的域组合。

用法：
    python -u _gate_corpus.py --root /root/autodl-tmp/corpus-clean --docs 1200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
from collections import Counter, defaultdict

EOS = 1
CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")
CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from |#include|#define|fn |func |package |"
    r"public |private |protected |static |template|return |if |for |while |"
    r"const |let |var |function |async |await |using |namespace |@\w+|//|/\*|\*|#)",
    re.M)

#: profile → 文体（与 _audit_by_genre.py 保持一致）
GENRE = {
    "zh": "zh", "novel": "zh", "news": "zh",
    "ic2_lit": "zh", "ic2_film": "zh", "ic2_tech": "zh", "ic2_news": "zh",
    "en": "en", "en_plus": "en", "en_plus3": "en",
    "code": "code", "code_plus": "code", "cpp_plus": "code",
    "java_plus": "code", "go_plus": "code",
    "math_plus": "math", "math2": "math", "mathwp": "math",
}
REP4_MAX = {"zh": 12.0, "en": 25.0, "code": None, "math": None}
DISP_MIN = 0.45
NEAR_DUP_MAX = 0.10      #: 跨集近重复上限
SHINGLE = 5
SIG_LEN = 64


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rep4(t: str) -> float:
    n = re.sub(r"\s+", "", t)
    if len(n) < 40:
        return 0.0
    g = [n[i:i + 4] for i in range(len(n) - 3)]
    c = Counter(g)
    return sum(v for v in c.values() if v > 1) / len(g) * 100


def sent_disp(t: str) -> float | None:
    """句长离散度 std/mean。句子按中英文句末标点切。"""
    ss = [s.strip() for s in re.split(r"[。！？!?\n]+", t) if 8 <= len(s.strip()) <= 400]
    if len(ss) < 12:
        return None
    import statistics as st
    m = st.mean(len(s) for s in ss)
    if m <= 0:
        return None
    return st.pstdev([len(s) for s in ss]) / m


def minhash(t: str) -> tuple[int, ...]:
    """64 元素 MinHash 签名（5-gram 字符 shingle）。"""
    n = re.sub(r"\s+", "", t)
    if len(n) < SHINGLE * 2:
        return ()
    hs = []
    for i in range(len(n) - SHINGLE + 1):
        h = hashlib.blake2b(n[i:i + SHINGLE].encode("utf-8"),
                            digest_size=8).digest()
        hs.append(int.from_bytes(h, "little"))
    #: 取 64 个最小值 —— 近似 MinHash，足够做 Jaccard 估计
    hs.sort()
    return tuple(hs[:SIG_LEN]) if len(hs) >= SIG_LEN else tuple(hs) + (0,) * (SIG_LEN - len(hs))


def jaccard_est(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / len(a)


def iter_docs(bins: list[pathlib.Path], tok, limit: int = 0):
    import numpy as np
    produced = 0
    for b in bins:
        try:
            arr = np.memmap(b, dtype=np.uint16, mode="r")
        except Exception:  # noqa: BLE001
            continue
        CH = 4_000_000
        for off in range(0, len(arr), CH):
            chunk = np.asarray(arr[off:off + CH], dtype=np.int64)
            pos = np.where(chunk == EOS)[0]
            prev = 0
            for e in pos:
                ids = chunk[prev:e]
                prev = e + 1
                if len(ids) >= 20:
                    yield tok.decode(ids.tolist())
                    produced += 1
                    if limit and produced >= limit:
                        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/corpus-clean")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--docs", type=int, default=1200)
    ap.add_argument("--out", default="/root/autodl-tmp/_gate_corpus.json")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    root = pathlib.Path(a.root)
    tok = Tokenizer.from_file(a.tok)
    profs = sorted(p for p in root.iterdir() if p.is_dir())
    if not profs:
        say(f"✗ {root} 下没有 profile")
        return 2
    say(f"语料闸 · {len(profs)} 个 profile · 每个抽 {a.docs} 篇\n")

    res: dict[str, dict] = {}
    sigs: dict[str, list[tuple[int, ...]]] = {}

    for pd in profs:
        genre = GENRE.get(pd.name, "zh")
        bins = [b for b in sorted(pd.rglob("*.bin")) if b.is_file()]
        if not bins:
            continue
        total_bytes = sum(b.stat().st_size for b in bins)
        reps: list[float] = []
        disps: list[float] = []
        mys: list[tuple[int, ...]] = []
        n = 0
        for t in iter_docs(bins, tok, limit=a.docs):
            n += 1
            if genre in ("zh", "en"):
                reps.append(rep4(t))
            else:
                reps.append(0.0)
            d = sent_disp(t)
            if d is not None:
                disps.append(d)
            if len(mys) < 400:                 #: 签名只留 400 篇，控内存
                mys.append(minhash(t))
        reps_s = sorted(reps)
        disps_s = sorted(disps)
        res[pd.name] = {
            "genre": genre, "bytes": total_bytes, "docs": n,
            "tokens": total_bytes // 2,
            "rep4_med": round(reps_s[len(reps_s) // 2], 1) if reps_s else None,
            "rep4_over": round(sum(1 for r in reps if r > (REP4_MAX.get(genre) or 99)) / max(n, 1) * 100, 1),
            "disp_med": round(disps_s[len(disps_s) // 2], 3) if disps_s else None,
        }
        sigs[pd.name] = mys
        r = res[pd.name]
        say(f"  {pd.name:14s} [{genre:4s}] {total_bytes/2**30:5.2f}GB "
            f"rep4 {str(r['rep4_med']):>5s}% 超阈 {r['rep4_over']:5.1f}% "
            f"句长离散 {str(r['disp_med']):>6s}")

    #: ③ 跨集近重复（两两比较，桶化加速）
    say("\n跨集 5-gram 近重复（MinHash，阈值 Jaccard≥0.8）")
    names = list(sigs)
    pairs: list[dict] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, B = names[i], names[j]
            if not sigs[A] or not sigs[B]:
                continue
            #: 用签名第 0 元素做桶，减少比较次数
            buckets: dict[int, list[tuple[int, ...]]] = defaultdict(list)
            for s in sigs[B]:
                if s:
                    buckets[s[0] >> 58].append(s)
            hit = 0
            for sa in sigs[A]:
                if not sa:
                    continue
                for sb in buckets.get(sa[0] >> 58, ()):
                    if jaccard_est(sa, sb) >= 0.8:
                        hit += 1
                        break
            frac = hit / len(sigs[A])
            if frac > 0.02:
                pairs.append({"a": A, "b": B, "overlap_a": round(frac, 3),
                              "overlap_b": round(hit / len(sigs[B]), 3)})
                say(f"  {A} ↔ {B}: A 中 {frac*100:.1f}% 在 B 里有近重复")

    #: 判定
    say("\n" + "=" * 88)
    say("**判定**")
    say("=" * 88)
    drop: set[str] = set()
    for name, r in res.items():
        why = []
        mx = REP4_MAX.get(r["genre"])
        if mx is not None and r["rep4_med"] is not None and r["rep4_med"] > mx:
            why.append(f"rep4 {r['rep4_med']}% > {mx}%")
        if r["disp_med"] is not None and r["disp_med"] < DISP_MIN:
            why.append(f"句长离散 {r['disp_med']} < {DISP_MIN}")
        if why:
            drop.add(name)
            say(f"  ❌ {name:14s} {'  '.join(why)}")
        else:
            say(f"  ✅ {name:14s} 通过")

    #: 近重复的两个集：留 token 多的
    for p in pairs:
        if p["overlap_a"] > NEAR_DUP_MAX and p["overlap_b"] > NEAR_DUP_MAX:
            a_tok = res[p["a"]]["tokens"]
            b_tok = res[p["b"]]["tokens"]
            loser = p["a"] if a_tok < b_tok else p["b"]
            if loser not in drop:
                drop.add(loser)
                say(f"  ❌ {loser:14s} 与另一个集近重复 {max(p['overlap_a'],p['overlap_b'])*100:.0f}%，"
                    f"且 token 更少 ⇒ 舍弃")

    keep = [n for n in res if n not in drop]
    kept_tok = sum(res[n]["tokens"] for n in keep)
    by_genre: dict[str, int] = {}
    for n in keep:
        by_genre[res[n]["genre"]] = by_genre.get(res[n]["genre"], 0) + res[n]["tokens"]
    say(f"\n**保留 {len(keep)} 域 · {kept_tok/1e9:.3f}B token**")
    for g, v in sorted(by_genre.items(), key=lambda kv: -kv[1]):
        say(f"  {g:5s} {v/1e9:6.3f}B ({v/max(kept_tok,1)*100:5.1f}%)")
    for g, v in sorted(by_genre.items(), key=lambda kv: -kv[1]):
        if v / max(kept_tok, 1) > 0.45 and len(by_genre) > 2:
            say(f"  ⚠️ {g} 占 {v/max(kept_tok,1)*100:.0f}% > 45% —— 偏科，"
                f"训练时要在 --mix 里降权")

    pathlib.Path(a.out).write_text(json.dumps(
        {"profiles": res, "drop": sorted(drop), "keep": keep,
         "pairs": pairs, "kept_tokens": kept_tok, "by_genre": by_genre,
         "criteria": {"rep4_max": REP4_MAX, "disp_min": DISP_MIN,
                      "near_dup_max": NEAR_DUP_MAX}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"\n→ {a.out}")
    say("通过 ⇒ 可以进冒烟闸（--tokens 2e8 + rep-3 检测）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
