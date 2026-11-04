# -*- coding: utf-8 -*-
"""FineWeb-Edu 中文流式取用：**拉一片 → 抽正文 → zstd → 删 parquet**。

## 为什么流式

`chinese-fineweb-edu-v2` 是 625 个 parquet、**共 565 GiB**，而盒子只剩 17 GB。
所以不能"先下完再处理"：一次只驻留**一个分片（~930 MiB）**，处理完立刻删，
峰值磁盘 ≈ 1 GB + 已产出的正文。

## 磁盘闸（最重要的一条）

**训练正在这张盘上写 checkpoint**（v11 / xlv8 在跑）。盘写满会让训练直接崩，
所以每片之前都检查 `free >= FLOOR_GB`，不够就**停**并写 `_STOP_DISK`，绝不硬撑。

## 质量

FineWeb-Edu 上游已经做过去重（来自 FineWeb 管线），所以这里**不做跨片去重**，
只做**便宜的逐条过滤**：长度、中文占比、重复字符比例；并记录 `score` 分布，
方便以后按分位再筛一刀。

用法：
    python _fwedu_fetch.py --max-shards 30 --floor-gb 6
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
REPO = "opencsg/chinese-fineweb-edu-v2"
T = pathlib.Path("/root/autodl-tmp")
OUT = T / "fwedu"                 # 产出的正文（.txt.zst）
CACHE = T / "_hfdl"               # HF 缓存（处理完就清）
STATS = T / "fwedu" / "_stats.jsonl"
STATE = T / "fwedu" / "_state.json"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MIN_CHARS = 200
MIN_CJK_RATIO = 0.30
MAX_REPEAT_RATIO = 0.30


def disk_free_gb() -> float:
    st = shutil.disk_usage(T)
    return st.free / 2 ** 30


def cjk_ratio(s: str) -> float:
    if not s:
        return 0.0
    n = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    return n / len(s)


def repeat_ratio(s: str) -> float:
    """最多重复字符的占比 —— 挡「哈哈哈哈…」「aaaa…」这类。"""
    if not s:
        return 1.0
    from collections import Counter
    return Counter(s).most_common(1)[0][1] / len(s)


def keep(text: str) -> bool:
    t = text.strip()
    if len(t) < MIN_CHARS:
        return False
    if cjk_ratio(t) < MIN_CJK_RATIO:
        return False
    return repeat_ratio(t) <= MAX_REPEAT_RATIO


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int, default=30)
    ap.add_argument("--floor-gb", type=float, default=6.0, help="磁盘低于这个数就停")
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()

    import zstandard as zstd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    done = int((json.loads(STATE.read_text()) if STATE.exists() else {}).get("next", a.start))
    print(f"[fwedu] 从第 {done} 片开始，最多 {a.max_shards} 片，磁盘下限 {a.floor_gb} GB", flush=True)

    cs = zstd.ZstdCompressor(level=10)
    for idx in range(done, min(done + a.max_shards, 625)):
        free = disk_free_gb()
        if free < a.floor_gb:
            msg = f"磁盘只剩 {free:.1f} GB < {a.floor_gb} GB ⇒ **停**（训练在写 checkpoint，不能塞满）"
            print(f"[fwedu] {msg}", flush=True)
            (OUT / "_STOP_DISK").write_text(msg, encoding="utf-8")
            return 0
        name = f"data/{idx:05d}.parquet"
        t0 = time.time()
        try:
            p = hf_hub_download(REPO, name, repo_type="dataset", cache_dir=str(CACHE))
        except Exception as e:                                   # noqa: BLE001
            print(f"[fwedu] {name} 下载失败：{type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(30)
            continue
        pf = pq.ParquetFile(p)
        cols = [c for c in ("text", "score") if c in pf.schema_arrow.names]
        kept = seen = 0
        scores: list[float] = []
        lines: list[str] = []
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            d = batch.to_pydict()
            for i, t in enumerate(d["text"]):
                seen += 1
                if keep(t):
                    lines.append(t.strip())
                    kept += 1
                    if "score" in d:
                        try:
                            scores.append(float(d["score"][i]))
                        except (TypeError, ValueError):
                            pass
        out = OUT / f"part-{idx:05d}.txt.zst"
        blob = ("\n\n".join(lines)).encode("utf-8")
        with out.open("wb") as f:
            f.write(cs.compress(blob))
        shutil.rmtree(CACHE / "datasets--" + REPO.replace("/", "--"), ignore_errors=True)
        try:
            pathlib.Path(p).unlink()
        except OSError:
            pass
        mean = sum(scores) / len(scores) if scores else -1
        rec = dict(shard=idx, seen=seen, kept=kept, keep_pct=round(kept / max(1, seen) * 100, 1),
                   text_mb=round(len(blob) / 2 ** 20, 1),
                   zst_mb=round(out.stat().st_size / 2 ** 20, 1),
                   est_tokens=round(len(blob) / 1.4798 / 1e6, 1),
                   mean_score=round(mean, 3), sec=round(time.time() - t0, 1),
                   free_gb=round(disk_free_gb(), 1))
        with STATS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        STATE.write_text(json.dumps({"next": idx + 1}), encoding="utf-8")
        print(f"[fwedu] {name}  {kept:,}/{seen:,} 条({rec['keep_pct']}%)  "
              f"正文 {rec['text_mb']} MB → zst {rec['zst_mb']} MB  "
              f"≈{rec['est_tokens']}M tokens  score均{mean:.2f}  "
              f"{rec['sec']}s  盘剩 {rec['free_gb']} GB", flush=True)
    print("[fwedu] 本轮跑完", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
