# filter_wiki.py —— 在 002 上跑：python filter_wiki.py zhwiki_histgeo_titles.txt ./zhwiki
# 读 6 个 parquet，按标题集合过滤，统计条数与正文字符数；内存峰值 <100 MB，0.5 核可跑。
import glob
import json
import os
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

titles_path, data_dir = sys.argv[1], sys.argv[2]
titles = {t for t in open(titles_path, encoding="utf-8").read().splitlines() if t}
value_set = pa.array(sorted(titles), type=pa.large_string())
print(f"清单 {len(titles):,} 条")

files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
assert len(files) == 6, f"期望 6 个 parquet，实际 {len(files)}"

total_rows = hits = chars = 0
out_path = os.path.join(data_dir, "matched.jsonl")
with open(out_path, "w", encoding="utf-8") as out:
    for path in files:
        pf = pq.ParquetFile(path)
        f_rows = f_hits = 0
        for batch in pf.iter_batches(batch_size=1000, columns=["title", "text"]):
            mask = pc.is_in(batch.column("title"), value_set=value_set)
            f_rows += batch.num_rows
            if not pc.any(mask).as_py():
                continue
            sel = batch.filter(mask)
            for ti, tx in zip(sel.column("title").to_pylist(),
                              sel.column("text").to_pylist()):
                f_hits += 1
                chars += len(tx)
                out.write(json.dumps({"title": ti, "chars": len(tx)}, ensure_ascii=False) + "\n")
        print(f"{os.path.basename(path)}: rows={f_rows:,} hits={f_hits:,}")
        total_rows += f_rows
        hits += f_hits

print(f"TOTAL rows={total_rows:,} hits={hits:,} chars={chars:,} "
      f"tokens≈{chars * 0.74:,.0f}")
assert total_rows == 1_384_748, "行数与 datasets-server /size 不一致，检查分片是否下全"
print("wrote", out_path)
