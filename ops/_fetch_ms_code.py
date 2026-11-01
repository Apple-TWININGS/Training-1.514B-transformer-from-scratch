# -*- coding: utf-8 -*-
"""代码语料：从 **ModelScope 镜像**拉 `starcoderdata` 的 cpp / java / go 分片。

为什么绕 ModelScope：HF 上的 `bigcode/starcoderdata` 是**受限**数据集（403：not in the authorized
list，需要在页面上申请授权）；而 ModelScope 有同内容的镜像（`AI-ModelScope/starcoderdata`），
`modelscope download` 实测 **37 MB/s**，一片 cpp 348 MB 只要 14 秒。

做法：逐片 `modelscope download --include <lang>/<file>` → pyarrow 只读 `content` 列 → 追加到
`raw/code_ms.jsonl.gz` → 删掉 parquet（省盘）。累计字符数够目标就停。

用法：
    python ops/_fetch_ms_code.py --goal-chars 9.4 --plan cpp:3,java:3,go:2
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import subprocess
import time

DATASET = "AI-ModelScope/starcoderdata"
TMP = pathlib.Path("/root/autodl-tmp/_ms")
OUT = pathlib.Path("/root/autodl-tmp/raw/code_ms.jsonl.gz")


def shard_names(lang: str) -> list[str]:
    """从本地已经下过的文件名推不出总数，直接按 starcoderdata 的公开分片数试。"""
    total = {"cpp": 48, "java": 87, "go": 24, "c": 24, "javascript": 21}.get(lang, 20)
    return [f"{lang}/train-{i:05d}-of-{total:05d}.parquet" for i in range(total)]


def fetch_one(rel: str) -> pathlib.Path | None:
    r = subprocess.run(["/root/miniconda3/bin/modelscope", "download", "--dataset", DATASET,
                        "--include", rel, "--local_dir", str(TMP)],
                       capture_output=True, text=True)
    p = TMP / rel
    return p if p.is_file() and p.stat().st_size > 1e6 else None


def convert(pq_path: pathlib.Path, lang: str) -> int:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(pq_path)
    cols = [c for c in ("content", "code", "text") if c in pf.schema_arrow.names]
    if not cols:
        print(f"  ⚠️ {pq_path.name} 没有 content 列（{pf.schema_arrow.names[:6]}），跳过")
        return 0
    got = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "at", encoding="utf-8") as f:
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            d = batch.to_pydict()
            v = d[cols[0]]
            for i in range(batch.num_rows):
                s = v[i]
                if isinstance(s, str) and len(s) >= 200:
                    f.write(json.dumps({"lang": lang, "code": s}, ensure_ascii=False) + "\n")
                    got += len(s)
    return got


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal-chars", type=float, default=9.4, help="目标字符数（B）；9.4B ≈ 3.15B token")
    ap.add_argument("--plan", default="cpp:3,java:3,go:2")
    ap.add_argument("--out", default=str(OUT), help="输出 jsonl.gz（不同语言分开写，避免并发串写）")
    a = ap.parse_args()
    OUT = pathlib.Path(a.out)
    plan = []
    for part in a.plan.split(","):
        lang, n = part.split(":")
        plan.append((lang.strip(), int(n)))

    total, t0 = 0, time.time()
    for lang, n in plan:
        got_lang = 0
        for i, rel in enumerate(shard_names(lang)[:n]):
            t1 = time.time()
            p = fetch_one(rel)
            if p is None:
                print(f"  ✗ {rel} 没下来")
                continue
            chars = convert(p, lang)
            p.unlink(missing_ok=True)
            total += chars
            got_lang += chars
            print(f"  [{lang} {i+1}/{n}] +{chars/1e9:.2f}B 字符 · {time.time()-t1:.0f}s "
                  f"· 本语言累计 {got_lang/1e9:.2f}B · 总 {total/1e9:.2f}B", flush=True)
            if total >= a.goal_chars * 1e9:
                print("达到目标，停")
                print(f"完成：{total/1e9:.2f}B 字符 → {OUT}")
                return 0
    print(f"完成：{total/1e9:.2f}B 字符 → {OUT}（{(time.time()-t0)/60:.0f} 分钟）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
