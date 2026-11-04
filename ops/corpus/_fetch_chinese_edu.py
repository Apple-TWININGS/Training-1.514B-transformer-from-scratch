#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""拉「已洗过」的中文网页语料（`opencsg/chinese-fineweb-edu`），直接分好词落成 bin。

为什么换源（用户 2026-10-31 决定）
--------------------------------
自建 PDF 抽取的语料体检结果：506 份里 397 份是噪声（广告 200、中文占比低 184、目录页 135）。
继续从二手资料里抠字，投入产出比太低。改用社区**已做过教育价值过滤**的中文语料。

口径（与 v21 其它分片一致）
--------------------------
* uint16 LE · **EOS=1 前缀** · 按 4096 token 切块；
* 只取正文列（`text` / `content` / `raw_content`），丢弃 <200 字的短样本；
* 产物 `<out>/<profile>-000.bin` + `state.json`。

用法
----
    set HF_ENDPOINT=https://hf-mirror.com
    python ops/corpus/_fetch_chinese_edu.py --parts 4 --profile zh_edu
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
EOS = 1
TOK = r"checkpoints\_sft250m\n336\tokenizer65k\tokenizer.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="opencsg/chinese-fineweb-edu")
    ap.add_argument("--parts", type=int, default=4, help="下载前几个 parquet 分片")
    ap.add_argument("--out", default=r"D:\_fetch\zh_edu")
    ap.add_argument("--profile", default="zh_edu")
    ap.add_argument("--keep-parquet", action="store_true")
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()

    import numpy as np
    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_raw"
    cache.mkdir(exist_ok=True)

    api = HfApi()
    files = [f for f in api.list_repo_files(args.repo, repo_type="dataset") if f.endswith(".parquet")]
    files.sort()
    pick = files[: args.parts]
    print(f"{args.repo}: {len(files)} 个 parquet，取前 {len(pick)} 个")
    local = []
    for f in pick:
        t0 = time.time()
        p = hf_hub_download(repo_id=args.repo, filename=f, repo_type="dataset",
                            local_dir=str(cache))
        print(f"  {f} → {pathlib.Path(p).stat().st_size / 1e6:.0f} MB · {time.time() - t0:.0f}s",
              flush=True)
        local.append(p)

    tk = Tokenizer.from_file(TOK)
    fh = open(out / f"{args.profile}-000.bin", "wb")
    tokens = docs = chars = 0
    import pyarrow.parquet as pq

    for p in local:
        pf = pq.ParquetFile(p)
        cols = set(pf.schema_arrow.names)
        col = next((c for c in ("text", "content", "raw_content") if c in cols), None)
        if col is None:
            print(f"  跳过 {pathlib.Path(p).name}：没有正文列 {sorted(cols)[:6]}")
            continue
        for batch in pf.iter_batches(batch_size=2000, columns=[col]):
            for txt in batch.column(0).to_pylist():
                if not txt or len(txt) < 200:
                    continue
                chars += len(txt)
                ids = tk.encode(txt).ids
                if len(ids) < 40:
                    continue
                # 按 chunk 切，块首放 EOS
                for i in range(0, len(ids), args.chunk):
                    seg = ids[i:i + args.chunk]
                    fh.write(np.asarray([EOS] + seg, dtype=np.uint16).tobytes())
                    tokens += len(seg) + 1
                    docs += 1
        print(f"  已处理 {pathlib.Path(p).name} · 累计 {tokens / 1e6:.1f}M token", flush=True)
    fh.close()

    state = {"profile": args.profile, "repo": args.repo, "parts": pick,
             "docs": docs, "tokens": tokens, "chars": chars,
             "shards": [{"file": f"{args.profile}-000.bin", "tokens": tokens}],
             "eos": EOS, "chunk": args.chunk,
             "note": "已过滤的中文网页语料（chinese-fineweb-edu），EOS 前缀"}
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token / {docs:,} 块 · {chars:,} 字符 → {out}")

    if not args.keep_parquet:
        for p in local:
            pathlib.Path(p).unlink(missing_ok=True)
        print("已删除原始 parquet（只留 bin）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
