#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""用真实的印尼语数据（fineweb-2 `ind_Latn`）测分词器压缩率。

只下 1 个 parquet 分片（约 100–200 MB），读前 300 篇，编完即删。
产出：印尼语 tokens/char，用来判断"要不要/能不能加印尼语"。
"""
from __future__ import annotations

import pathlib
import re
import tempfile
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}
URL = "https://hf-mirror.com/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/ind_Latn/train/000_00000.parquet"
TOK = "checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json"


def main() -> int:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tmp = pathlib.Path(tempfile.gettempdir()) / "id_sample.parquet"
    print("下载分片…", flush=True)
    with urllib.request.urlopen(urllib.request.Request(URL, headers=UA), timeout=600) as r, \
            open(tmp, "wb") as f:
        f.write(r.read())
    print(f"  {tmp.stat().st_size / 1e6:.0f} MB", flush=True)

    pf = pq.ParquetFile(tmp)
    cols = set(pf.schema_arrow.names)
    col = "text" if "text" in cols else sorted(cols)[0]
    texts: list[str] = []
    for batch in pf.iter_batches(batch_size=200, columns=[col]):
        texts.extend([t for t in batch.column(0).to_pylist() if t and len(t) > 200])
        if len(texts) >= 300:
            break
    sample = re.sub(r"\s+", " ", " ".join(texts[:300]))

    tk = Tokenizer.from_file(TOK)
    ids = tk.encode(sample).ids
    print(f"印尼语：{len(sample):,} 字符 · {len(ids):,} token · "
          f"**{len(ids) / len(sample):.3f} token/字符**")
    # 对照：英文（同一批 parquet 里的英文句子凑一段）
    en = ("The quick brown fox jumps over the lazy dog. " * 40)
    en_ids = tk.encode(en).ids
    print(f"英语（模板句）：{len(en):,} 字符 · {len(en_ids):,} token · "
          f"{len(en_ids) / len(en):.3f} token/字符")
    zh = ("中文分词器的压缩率通常按每个汉字一个或多个 token 计算，这里用一段说明文字做对照。" * 20)
    zh_ids = tk.encode(zh).ids
    print(f"中文（模板句）：{len(zh):,} 字符 · {len(zh_ids):,} token · "
          f"{len(zh_ids) / len(zh):.3f} token/字符")
    tmp.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
