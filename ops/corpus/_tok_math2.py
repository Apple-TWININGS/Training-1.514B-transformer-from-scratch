"""数学语料 → bin（独立脚本，含修正后的闸）。

## 为什么数学不能用 rep4

上一版用「篇内 4-gram 重复 ≤30%」判数学 ⇒ **322,233 篇正常解题过程被砍**。
原因和代码那路一样：**数学公式天然反复出现**（`x = `、`\\frac`、`= `、`$`），
字符 4-gram 重复率对数学没有判别力。

数学改用三条：
  · 长度 ≥120 字
  · **至少 2 个解题过程标记**（Step/Solution/\\boxed/所以/因此/解：/证明/⇒/$/\\frac）
  · **精确哈希去重**（只抓逐字相同的）
  · **不算 rep4**

三个源：
  `_raw_numina`      AI-MO/NuminaMath-CoT（86 万题，显式 CoT）
  `_raw_owm`         open-web-math（数学网页/教材）
  `corpus-md/math`   MNBVC math_cot（中文逐步推理）
"""
from __future__ import annotations

import gzip
import json
import pathlib
import re
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

T = pathlib.Path("/root/autodl-tmp")
EOS = 1
tok = Tokenizer.from_file(str(T / "tokenizer65k" / "tokenizer.json"))
MARKS = ("Step", "step", "Solution", "solution", "\\boxed", "所以", "因此",
         "解：", "解:", "证明", "⇒", "\\frac", "\\times", "$", "=")

SOURCES = [
    ("numina", T / "_raw_numina"),
    ("owm", T / "_raw_owm"),
    ("mdmath", T / "corpus-md" / "math"),
]

seen: set[str] = set()
grand = 0
for label, src in SOURCES:
    if not src.is_dir():
        print(f"  {label}: 目录不存在，跳过", flush=True)
        continue
    files = sorted(src.rglob("*.parquet")) + sorted(src.rglob("*.jsonl.gz"))
    if not files:
        print(f"  {label}: 没有 parquet/jsonl.gz", flush=True)
        continue
    out = T / "corpus-clean" / f"math_{label}.bin"
    fh = open(out, "wb")
    buf: list[int] = []
    ndoc = 0
    drop = {"过短": 0, "无解题过程": 0, "重复": 0}
    t0 = time.time()

    def flush() -> None:
        global buf
        if len(buf) >= 4_000_000:
            fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
            buf = []

    for f in files:
        rows: list[dict] = []
        try:
            if f.suffix == ".parquet":
                for rb in pq.ParquetFile(str(f)).iter_batches(batch_size=500):
                    rows.extend(rb.to_pylist())
            else:
                with gzip.open(f, "rt", encoding="utf-8", errors="replace") as g:
                    for line in g:
                        try:
                            d = json.loads(line)
                        except Exception:  # noqa: BLE001
                            continue
                        ps = [str((p or {}).get("内容") or "")
                              for p in (d.get("段落") or [])]
                        rows.append({"text": "\n".join(x for x in ps if x)})
        except Exception as e:  # noqa: BLE001
            print(f"    ⚠️ {f.name}: {type(e).__name__}: {str(e)[:50]}", flush=True)
            continue

        batch: list[str] = []
        for row in rows:
            t = ""
            for k in ("solution", "answer", "text", "content", "问题", "回答"):
                v = row.get(k)
                if isinstance(v, str) and len(v) > 60:
                    t = v
                    break
            if not t:
                for v in row.values():
                    if isinstance(v, str) and len(v) > len(t):
                        t = v
            if len(t) < 120:
                drop["过短"] += 1
                continue
            if sum(t.count(m) for m in MARKS) < 2:
                drop["无解题过程"] += 1
                continue
            h = str(hash(re.sub(r"\s+", "", t)))
            if h in seen:
                drop["重复"] += 1
                continue
            if len(seen) >= 5_000_000:
                seen.clear()
            seen.add(h)
            batch.append(t)
            ndoc += 1
        if batch:
            for e in tok.encode_batch(batch):
                if e.ids:
                    buf.extend(e.ids)
                    buf.append(EOS)
            flush()
        print(f"    {f.name}: 累计 {ndoc:,} 篇", flush=True)

    if buf:
        fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
    fh.close()
    n = out.stat().st_size // 2
    grand += n
    print(f"  ✓ {label}: **{n/1e9:.3f}B token** · {ndoc:,} 篇 · "
          + " · ".join(f"{k} {v:,}" for k, v in drop.items())
          + f" · {time.time()-t0:.0f}s", flush=True)

print(f"  **数学合计 {grand/1e9:.3f}B**", flush=True)
