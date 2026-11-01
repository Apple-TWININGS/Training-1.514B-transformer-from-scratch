# -*- coding: utf-8 -*-
"""JihuLab Code（GitLab 中国）→ 按语言拆分的 raw：**带 license 过滤**。

这是唯一一批"带中文注释的企业级 Java/Go/C++"，价值在"中国环境里的写法规矩"。
但它是从真实仓库抓的，**必须按 license 过滤**：只留宽松许可（MIT/Apache/BSD/ISC/MPL/Unlicense），
GPL/AGPL 一律丢 —— 我们后面 API 要商用。

用法：
    python ops/_filter_jihulab.py
"""
from __future__ import annotations

import collections
import gzip
import json
import pathlib
import re

SRC = pathlib.Path("/root/autodl-tmp/raw_extra/jihulab.parquet")
OUTDIR = pathlib.Path("/root/autodl-tmp/raw")
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "mpl-2.0",
              "unlicense", "0bsd", "bsl-1.0", "zlib", "cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0"}
LANG_MAP = {"java": "java", "go": "go", "c++": "cpp", "c": "c", "cpp": "cpp"}
BAN_PATH = re.compile(r"third[_-]?party|/vendor/|node_modules|\.min\.|/generated?/|/build/|/dist/")
MIN_LEN, MAX_LEN = 400, 200_000


def main() -> int:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(SRC)
    print(f"行数 {pf.metadata.num_rows:,} · 列 {pf.schema_arrow.names}")
    outs: dict[str, gzip.GzipFile] = {}
    stat = collections.Counter()
    lic = collections.Counter()
    for batch in pf.iter_batches(batch_size=1024,
                                 columns=["code", "path", "language", "license"]):
        d = batch.to_pydict()
        for code, path, lang, license_ in zip(d["code"], d["path"], d["language"], d["license"]):
            if not isinstance(code, str) or not isinstance(lang, str):
                continue
            lg = LANG_MAP.get(lang.strip().lower())
            if not lg:
                continue
            license_s = (license_ or "").strip().lower()
            lic[license_s] += 1
            if license_s not in PERMISSIVE:
                stat[f"license 不合规({license_s or '空'})"] += 1
                continue
            if not (MIN_LEN <= len(code) <= MAX_LEN):
                stat["长度越界"] += 1
                continue
            if BAN_PATH.search(path or ""):
                stat["vendor/生成目录"] += 1
                continue
            if lg not in outs:
                p = OUTDIR / f"jihulab_{lg}.jsonl.gz"
                outs[lg] = gzip.open(p, "at", encoding="utf-8")
                print(f"  → {p}")
            outs[lg].write(json.dumps({"lang": lg, "code": code, "license": license_s,
                                       "path": path}, ensure_ascii=False) + "\n")
            stat[f"保留 {lg}"] += 1
    for f in outs.values():
        f.close()
    print("\n保留：", {k: v for k, v in stat.items() if k.startswith("保留")})
    print("剔除：", {k: v for k, v in stat.items() if not k.startswith("保留")})
    print("license 分布（前 8）：", dict(lic.most_common(8)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
