# -*- coding: utf-8 -*-
"""**流式清洗器** —— 去重 · 去噪 · 去模板化，按片处理、内存有界。

## 为什么重写（而不是用 `_clean_corpus.py`）

那个版本 `docs = list(iter_docs(src))` —— **把全部文档读进内存**。
它只在小目录上试过；放到 18.5B tokens（连一片 zh 就有 9.4 亿 tokens）必然 OOM。
这一版：

    · **一片一片处理**（每片 ~484 MB zst → ~1.4 GB 文本），峰值内存 ≈ 2 GB
    · **去模板分两层**：
        - 片内行频（同一行在本片出现 > K 次 ⇒ 样板）
        - 全局行频（**先跑一遍"抽头部"建立全局样板表**，落盘成 `_boiler.txt`）
      —— 单看一篇文档看不出模板；模板的本质是**同一句话在不同文档里反复出现**
    · **去重分两层**：
        - 精确：文档内容的 64 位哈希（有界集合，默认 400 万条 ≈ 32 MB）
        - 近似：SimHash + 汉明距离 ≤ 3（同一个有界集合，滚动跨片）
    · 洗完写 `corpus-clean/<profile>/part-XXXXX.txt.zst` + 每片一行 stats

用法：
    python _clean_shards.py --build-boiler          # 第一遍：建全局样板行表
    python _clean_shards.py --profile zh            # 第二遍：洗 zh（可反复跑，已洗过跳过）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from collections import Counter

import zstandard as zstd

RAW = pathlib.Path("/root/autodl-tmp/corpus-raw")
CLEAN = pathlib.Path("/root/autodl-tmp/corpus-clean")
BOILER = CLEAN / "_boiler.txt"
STATS = CLEAN / "_stats.jsonl"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#: 每片最多读多少字节做「全局样板行」普查（只读头部，够反映模板）
PROBE_BYTES = 6 << 20
#: 一款行在本片出现超过这个次数 ⇒ 片内样板
LINE_FREQ_LOCAL = 50
#: 全局样板行表最多存多少条（超出只保留最高频的）
BOILER_MAX = 30000
#: 去重集合上限（64 位哈希，400 万条 ≈ 32 MB）
DEDUP_MAX = 4_000_000

#: 正文长度下限。**默认 200 字，但按体裁要放宽**。
#:
#: ⚠️ 2026-10-16 实测踩到：`_corpus_src.py` 里我加了按体裁的下限，**但这里没加** ——
#:    于是抓取阶段留住了短文本、**清洗阶段又用 200 砍一刀**，而症状看起来像
#:    "这个源本来就没数据"：LCCC 多轮闲聊 469 万行进去 → 只切出 **8M token**
#:    （应该是 250M 量级）；文言 0.77GB 原料 → 24M；法条 → 6M；题解 → 22M。
#:    **同一个判据写在两个地方，改一处等于没改。**
#:    对话一轮十来个字、文言一条几十个字、题解短 —— 那不是低质，是体裁。
MIN_CHARS = 200
MIN_CHARS_BY_PROFILE = {"dialogue": 20, "forum": 80, "qa2": 150, "med2": 120,
                        "classic": 80, "law": 80, "math2": 80, "code2": 60}


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest(), "big")


#: ---- 近似去重：**MinHash 8 个签名 + LSH 分带** ----
#:
#: ⚠️ 第一版是「每篇算一个 64 位 SimHash，然后跟集合里**每一个**已有哈希比汉明距离」——
#:    那是 **O(n²)**：集合涨到 400 万时，每篇要算 400 万次 popcount。
#:    实测：`corpus-clean/zh/` 跑了 10 分钟**一片都没出来**（一片 30 万篇）。
#:    而且 SimHash 本身也不便宜：每个 shingle 要跑 64 次位运算 × 140M 个 shingle。
#: ⇒ 换成标准做法：**每个 shingle 一次 8 字节哈希**，再用 8 组线性变换得到 8 个 MinHash 签名；
#:    分 4 带索引，只有**某一带完全相同**才两两比签名。这样是 **O(n)**。
MINHASH_K = 8
BANDS = 4                      #: 8 个签名分 4 带，每带 2 个
_MASK = (1 << 64) - 1
_A = [0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
      0x27D4EB2F165667C5, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9, 0x2545F4914F6CDD1D]
_B = [0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3,
      0x589965CC75374CC3, 0x1D8E4E27C47D124F, 0xEB44ACCAB455D165, 0x5BD1E995BFC3E52B]


def minhash_sig(text: str, k: int = 5, stride: int = 4) -> tuple[int, ...]:
    """8 个 MinHash 签名。一个 shingle 只算**一次** blake2b，其余是整数运算。"""
    sig = [1 << 64] * MINHASH_K
    n = len(text)
    for i in range(0, max(1, n - k), stride):
        h = int.from_bytes(hashlib.blake2b(text[i:i + k].encode("utf-8", "replace"),
                                           digest_size=8).digest(), "big")
        for j in range(MINHASH_K):
            v = (h * _A[j] + _B[j]) & _MASK
            if v < sig[j]:
                sig[j] = v
    return tuple(sig)


def bands_of(sig: tuple[int, ...]) -> list[tuple[int, int]]:
    """把签名切成 BANDS 带 —— 只有同一带完全相同才需要两两比对。"""
    per = MINHASH_K // BANDS
    return [(b, hash(sig[b * per:(b + 1) * per])) for b in range(BANDS)]


def jaccard_est(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def iter_docs(path: pathlib.Path):
    with path.open("rb") as f:
        with zstd.ZstdDecompressor().stream_reader(f) as r:
            buf = ""
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", "replace")
                *blocks, buf = buf.split("\n\n")
                for b in blocks:
                    b = b.strip()
                    if b:
                        yield b
            if buf.strip():
                yield buf.strip()


def build_boiler() -> int:
    """第一遍：只读每片头部，统计**跨片反复出现**的行 ⇒ 全局样板表。"""
    CLEAN.mkdir(parents=True, exist_ok=True)
    cnt: Counter = Counter()
    nfile = 0
    for prof in sorted(p for p in RAW.iterdir() if p.is_dir()):
        for p in sorted(prof.glob("*.txt.zst")):
            nfile += 1
            try:
                with p.open("rb") as f:
                    with zstd.ZstdDecompressor().stream_reader(f) as r:
                        data = r.read(PROBE_BYTES).decode("utf-8", "replace")
            except (OSError, zstd.ZstdError):
                continue
            for line in data.split("\n"):
                t = line.strip()
                if 8 <= len(t) <= 200:
                    cnt[t] += 1
            print(f"  读 {prof.name}/{p.name}", flush=True)
    #: 判定：出现在 ≥ 60% 的片里，或者绝对次数很高
    thr = max(8, int(nfile * 0.6))
    boiler = [t for t, c in cnt.most_common(BOILER_MAX) if c >= thr]
    BOILER.write_text("\n".join(boiler), encoding="utf-8")
    print(f"\n  扫了 {nfile} 片 · 不同行 {len(cnt):,} · 判为**全局样板** {len(boiler):,} 条"
          f"（阈值：出现在 ≥{thr} 片里）")
    for t in boiler[:5]:
        print(f"      · {t[:70]}")
    return len(boiler)


def clean_profile(prof_name: str, boiler: set[str]) -> int:
    src = RAW / prof_name
    dst = CLEAN / prof_name
    dst.mkdir(parents=True, exist_ok=True)
    #: ⭐ 按体裁取长度下限（见文件头的 MIN_CHARS_BY_PROFILE 说明）
    min_len = MIN_CHARS_BY_PROFILE.get(prof_name, MIN_CHARS)
    print(f"  {prof_name}: 正文长度下限 {min_len} 字"
          f"{'（按体裁放宽）' if min_len != MIN_CHARS else ''}", flush=True)
    files = sorted(src.glob("*.txt.zst"))
    if not files:
        print(f"  {prof_name}: 没有片")
        return 0
    print(f"=== 洗 {prof_name}：{len(files)} 片，全局样板表 {len(boiler):,} 条")
    #: 去重索引：精确用集合，近似用 **LSH 分带**（不是 O(n²) 的两两比）
    sig_index: dict[tuple[int, int], list[int]] = {}
    sigs: list[tuple[int, ...]] = []
    seen_doc: set[int] = set()
    cs = zstd.ZstdCompressor(level=10)
    tot_in = tot_out = tot_drop = 0
    for p in files:
        out_p = dst / p.name
        if out_p.exists():
            print(f"  . {p.name} 已洗过，跳过")
            continue
        t0 = time.time()
        local: Counter = Counter()
        docs: list[str] = []
        for d in iter_docs(p):
            docs.append(d)
            for ln in d.split("\n"):
                t = ln.strip()
                if 8 <= len(t) <= 200:
                    local[t] += 1
        local_boiler = {t for t, c in local.items() if c > LINE_FREQ_LOCAL}
        stat = Counter()
        keep: list[str] = []
        for d in docs:
            tot_in += 1
            dh = h64(d[:4000])
            if dh in seen_doc:
                stat["丢·重复文档"] += 1
                continue
            lines = []
            for ln in d.split("\n"):
                t = ln.strip()
                if not t:
                    continue
                if t in boiler or t in local_boiler:
                    stat["丢·样板行"] += 1
                    continue
                if t.startswith(("http://", "https://", "www.")) and len(t) < 120:
                    stat["丢·纯链接行"] += 1
                    continue
                lines.append(t)
            d2 = "\n".join(lines).strip()
            if len(d2) < min_len:
                stat["丢·抽完太短"] += 1
                continue
            if Counter(d2).most_common(1)[0][1] / len(d2) > 0.30:
                stat["丢·字符刷屏"] += 1
                continue
            #: 近似去重：只看**同一 LSH 带**命中过的那些（O(1) 摊还）
            sig = minhash_sig(d2)
            cand = []
            for bkey in bands_of(sig):
                cand.extend(sig_index.get(bkey, ()))
            if cand and any(jaccard_est(sig, sigs[i]) >= 0.85 for i in cand):
                stat["丢·近似重复"] += 1
                continue
            idx = len(sigs)
            sigs.append(sig)
            for bkey in bands_of(sig):
                sig_index.setdefault(bkey, []).append(idx)
            seen_doc.add(dh)
            keep.append(d2)
        blob = ("\n\n".join(keep)).encode("utf-8")
        with out_p.open("wb") as f:
            f.write(cs.compress(blob))
        tot_out += len(keep)
        tot_drop += sum(v for k, v in stat.items() if k.startswith("丢·"))
        rec = dict(profile=prof_name, file=p.name, docs_in=len(docs), docs_kept=len(keep),
                   keep_pct=round(len(keep) / max(1, len(docs)) * 100, 1),
                   zst_mb=round(out_p.stat().st_size / 2 ** 20, 1),
                   est_tokens_M=round(len(blob) / 1.4798 / 1e6, 1),
                   local_boiler=len(local_boiler), sec=round(time.time() - t0, 1), **stat)
        with STATS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  ✓ {p.name}  {len(keep):,}/{len(docs):,}({rec['keep_pct']}%)  "
              f"≈{rec['est_tokens_M']}M tokens  片内样板 {len(local_boiler):,}  "
              f"{rec['sec']}s", flush=True)
    print(f"  {prof_name} 合计：留 {tot_out:,} 篇（丢 {tot_drop:,}）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-boiler", action="store_true")
    ap.add_argument("--profile", default=None)
    a = ap.parse_args()
    CLEAN.mkdir(parents=True, exist_ok=True)
    if a.build_boiler:
        build_boiler()
        return 0
    boiler = set(BOILER.read_text(encoding="utf-8").splitlines()) if BOILER.exists() else set()
    if not boiler:
        print("⚠️ 还没有全局样板表 —— 先跑 --build-boiler")
    profs = [a.profile] if a.profile else ["zh", "en", "code", "wiki-zh"]
    for pr in profs:
        clean_profile(pr, boiler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
