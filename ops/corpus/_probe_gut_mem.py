"""定位 Gutenberg 分词在 002 上被 Killed 的真实原因：逐步骤打印 RSS 与 cgroup 计数。

跑法：/root/miniconda3/bin/python -u /root/_probe_gut_mem.py
"""
from __future__ import annotations

import glob
import os
import resource
import time


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def cg(rel, name):
    for base in ("/sys/fs/cgroup", "/sys/fs/cgroup/unified", "/sys/fs/cgroup/memory"):
        p = os.path.join(base, rel, name) if rel else os.path.join(base, name)
        if os.path.exists(p):
            try:
                return open(p).read().strip()
            except OSError:
                pass
    return "?"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] peakRSS={rss_mb():7.1f}MB {m}", flush=True)


rel = ""
for line in open("/proc/self/cgroup"):
    parts = line.strip().split(":", 2)
    if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
        rel = parts[2].lstrip("/")
say(f"cgroup={rel!r}")
say(f"limits: max={cg(rel, 'memory.max')} high={cg(rel, 'memory.high')} "
    f"current={cg(rel, 'memory.current')} events={cg(rel, 'memory.events')}")
say(f"nproc={os.cpu_count()}")

f = sorted(glob.glob("/root/gutenberg_hf/**/*.parquet", recursive=True))[0]
say(f"file={f} {os.path.getsize(f)/1e6:.1f}MB")

import pyarrow.parquet as pq  # noqa: E402

say("import pyarrow ok")
pf = pq.ParquetFile(f)
say(f"parquet opened: rows={pf.metadata.num_rows:,} rg={pf.metadata.num_row_groups}")
batch = next(pf.iter_batches(batch_size=8, columns=["TEXT"]))
say(f"first batch 8 rows ok, nbytes={batch.nbytes/1e6:.2f}MB")
col = batch.column(0)
say(f"lens: {[len(x or '') for x in col.to_pylist()][:8]}")
text = col[0].as_py()
say(f"first text len={len(text):,} head={text[:80]!r}")

from tokenizers import Tokenizer  # noqa: E402

tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
say("tokenizer loaded")
ids = tk.encode(text).ids
say(f"encoded 1 doc → {len(ids):,} ids")

from array import array  # noqa: E402

a = array("H")
for t in col.to_pylist():
    a.extend(tk.encode(t).ids)
say(f"8 docs extended → {len(a):,} tokens, array {len(a)*2/1e6:.2f}MB")
say("OK — 小批量完全没问题，问题不在这里")
