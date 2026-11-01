# -*- coding: utf-8 -*-
"""语料去重 v2（流式，内存有界）：`memmap` 分块读，逐篇判 8-gram 重复率，超阈值的整篇丢弃。

v1 的教训：`np.fromfile` 把整个 profile 读进内存 —— `code` 是 17 GB，
数据机的 cgroup 直接 SIGKILL（`rc=137`，3 秒就死）。这里改成：

    · `np.memmap` 映射，不复制；
    · 32M token 一块，块内按 eos 切文档，跨块的半篇留到下一块（carry）；
    · 输出边写边刷（每 ~200 MB 落盘一次），不攒 list；
    · 内存峰值 = 一块(64 MB) + 一篇的哈希(<40 KB) + 输出缓冲(200 MB)。

用法：
    python ops/dedup_corpus.py --root /root/autodl-tmp/corpus-65k \
        --out /root/autodl-tmp/corpus-65k-v2 --threshold 0.10 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import random
import os
import pathlib
import time

import numpy as np

DIRTY = ["tool2", "med", "code", "tool", "math2", "law", "math", "forum",
         "code_ms", "med2", "math3", "math_merged"]
EOS = 1
MIX = np.uint64(0x100000001B3)
CHUNK = 8_000_000           #: token / 块（数据机 cgroup 2 GB，小块更稳）
FLUSH_BYTES = 64_000_000    #: 输出缓冲上限
MAXDOC = 8192
#: ⚠️ 坑：code/code_ms 这类 profile **没有 eos 分隔**，carry 会一路涨到 GB 级 ⇒ OOM。
CARRY_MAX = 65_536


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ngram_ratio(ids: np.ndarray, k: int = 8) -> float:
    n = len(ids)
    if n < k * 4:
        return 0.0
    h = np.zeros(n - k + 1, dtype=np.uint64)
    for j in range(k):
        h *= MIX
        h ^= ids[j:n - k + 1 + j].astype(np.uint64)
    return 1.0 - np.unique(h).size / float(h.size)


def split_docs(buf: np.ndarray):
    """按 eos 切，返回 (文档列表, 余下未闭合的尾巴)。"""
    idx = np.flatnonzero(buf == EOS)
    if len(idx) == 0:
        return [], buf
    docs, start = [], 0
    for cut in idx:
        seg = buf[start:cut + 1]
        if len(seg) >= 16:
            for i in range(0, len(seg), MAXDOC):
                docs.append(seg[i:i + MAXDOC])
        start = cut + 1
    return docs, buf[start:]


def process(name: str, src: pathlib.Path, dst: pathlib.Path, thr: float, dry: bool) -> dict:
    mm = np.memmap(str(src), dtype=np.uint16, mode="r")
    total = len(mm)
    keep_n = drop_n = kept_tok = drop_tok = 0
    #: ⚠️ 之前把所有 per-doc 重复率都放进 list —— code 有 4557 万篇 ⇒ 4500 万个 Python
    #: float 对象 ≈ 1.4 GB，2 GB cgroup 直接被 OOM kill（rc=137）。
    #: 改成：只保留**有界样本**（分母仍用真实计数），中位数照旧可算。
    ratio_sample: list[float] = []
    SAMPLE_MAX = 200_000
    buf_out: list[np.ndarray] = []
    buf_bytes = 0
    fh = None
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        fh = open(dst, "wb")

    def flush() -> None:
        nonlocal buf_bytes
        if fh is not None and buf_out:
            np.concatenate(buf_out).tofile(fh)
        buf_out.clear()
        buf_bytes = 0

    carry = np.empty(0, dtype=np.uint16)
    pos = 0
    while pos < total:
        blk = np.asarray(mm[pos:pos + CHUNK])
        pos += CHUNK
        #: 尾巴太长就先当普通块处理掉（防止 carry 无限增长）
        if len(carry) > CARRY_MAX:
            docs0, carry = split_docs(carry)
            if not docs0:                    #: 完全没有 eos ⇒ 硬切成 MAXDOC 块
                docs0 = [carry[i:i + MAXDOC] for i in range(0, len(carry), MAXDOC)]
                carry = np.empty(0, dtype=np.uint16)
            for seg in docs0:
                r = ngram_ratio(seg)
                if len(ratio_sample) < SAMPLE_MAX:
                    ratio_sample.append(r)
                if r > thr:
                    drop_n += 1
                    drop_tok += len(seg)
                else:
                    keep_n += 1
                    kept_tok += len(seg)
                    if not dry:
                        buf_out.append(seg)
                        buf_bytes += seg.nbytes
                        if buf_bytes >= FLUSH_BYTES:
                            flush()
        buf = np.concatenate([carry, blk]) if len(carry) else blk
        docs, carry = split_docs(buf)
        for seg in docs:
            r = ngram_ratio(seg)
            if len(ratio_sample) < SAMPLE_MAX:
                ratio_sample.append(r)
            if r > thr:
                drop_n += 1
                drop_tok += len(seg)
                continue
            keep_n += 1
            kept_tok += len(seg)
            if not dry:
                buf_out.append(seg)
                buf_bytes += seg.nbytes
                if buf_bytes >= FLUSH_BYTES:
                    flush()
        del blk, buf
        if (pos // CHUNK) % 20 == 0:
            log(f"  {name}: {pos/1e9:.2f}/{total/1e9:.2f}B · 丢 {drop_n} 篇 · "
                f"保留 {kept_tok/1e9:.2f}B")
    if len(carry) > 16:                      # 收尾：最后没闭合的那篇
        r = ngram_ratio(carry)
        if len(ratio_sample) < SAMPLE_MAX:
            ratio_sample.append(r)
        if r > thr:
            drop_n += 1
            drop_tok += len(carry)
        else:
            keep_n += 1
            kept_tok += len(carry)
            if not dry:
                buf_out.append(carry)
    flush()
    if fh is not None:
        fh.close()
    med = float(np.median(ratio_sample)) if ratio_sample else 0.0
    n_docs = keep_n + drop_n
    log(f"  {name}: 文档 {n_docs} · 丢 {drop_n} ({drop_n/max(1,n_docs)*100:.1f}%) · "
        f"token {total/1e9:.2f}B → {kept_tok/1e9:.2f}B · 中位重复率 {med:.4f}")
    del mm
    return {"profile": name, "docs": n_docs, "dropped": drop_n,
            "tok_in": int(total), "tok_out": int(kept_tok), "median_rep": round(med, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/corpus-65k")
    ap.add_argument("--out", default="/root/autodl-tmp/corpus-65k-v2")
    ap.add_argument("--threshold", type=float, default=0.10)
    ap.add_argument("--profiles", default=",".join(DIRTY))
    ap.add_argument("--only", help="只跑指定 profile（逗号分隔），便于先小规模验证")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    root, out = pathlib.Path(a.root), pathlib.Path(a.out)
    names = [p.name for p in sorted(root.iterdir()) if p.is_dir()]
    dirty = [n for n in a.profiles.split(",") if n in names]
    if a.only:
        dirty = [n for n in a.only.split(",") if n in names]
    log(f"profile {len(names)} · 需洗 {len(dirty)} · 阈值 {a.threshold} · "
        f"{'干跑' if a.dry_run else '实跑'} · 块 {CHUNK//1_000_000}M token")

    stats = []
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    for n in names:
        src = root / n / "train-00000.bin"
        dst = out / n / "train-00000.bin"
        if n not in dirty:
            if not a.dry_run:
                (out / n).mkdir(parents=True, exist_ok=True)
                link = out / n / "train-00000.bin"
                if not link.exists() and src.is_file():
                    os.symlink(src, link)
            continue
        if not src.is_file():
            log(f"  {n}: 没有 train-00000.bin，跳过")
            continue
        stats.append(process(n, src, dst, a.threshold, a.dry_run))

    tot_in = sum(s["tok_in"] for s in stats)
    tot_out = sum(s["tok_out"] for s in stats)
    log(f"小计：{tot_in/1e9:.2f}B → {tot_out/1e9:.2f}B（保留 {tot_out/max(1,tot_in)*100:.1f}%）")
    if not a.dry_run:
        p = out / "_dedup_stats.json"
        old = json.loads(p.read_text(encoding="utf-8"))["rows"] if p.is_file() else []
        rows = {r["profile"]: r for r in old}
        for s in stats:
            rows[s["profile"]] = s
        p.write_text(json.dumps({"threshold": a.threshold, "rows": list(rows.values())},
                                ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"统计 -> {p}")

        #: —— 写 manifest.json（目录里光有 .bin 不算完：下游按 manifest 认 profile/ token 数）——
        import os as _os
        prof = {}
        total_tok = 0
        for pd in sorted(out.iterdir()):
            if not pd.is_dir():
                continue
            shards, tok = [], 0
            for f in sorted(pd.glob("*.bin")):
                n = f.stat().st_size // 2          #: uint16 ⇒ 2 字节/token
                shards.append({"file": f.name, "tokens": n})
                tok += n
            if shards:
                prof[pd.name] = {"train_tokens": tok, "shards": shards}
                total_tok += tok
        base = {}
        src_mf = root / "manifest.json"
        if src_mf.is_file():
            m = json.loads(src_mf.read_text(encoding="utf-8"))
            for k in ("tokenizer", "tokenizer_md5", "vocab_size", "eos", "shard_tokens"):
                if k in m:
                    base[k] = m[k]
        base.update({"profiles": prof, "total_train_tokens": total_tok,
                     "dedup": {"threshold": a.threshold,
                               "dropped_profiles": [s["profile"] for s in stats]}})
        (out / "manifest.json").write_text(json.dumps(base, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
        log(f"写 manifest：{len(prof)} 个 profile · {total_tok/1e9:.2f}B token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
