# -*- coding: utf-8 -*-
"""导出 4 个 SFT 版本的完整配比到 JSON，供本地生成 Excel。"""
import collections
import io
import json
import os

FILES = {
    "A_pro": "/root/autodl-tmp/sft/sft_pro_A.json",
    "A_gen": "/root/autodl-tmp/sft/sft_general_A.json",
    "B_pro": "/root/autodl-tmp/sft/sft_pro_v5.json",
    "B_gen": "/root/autodl-tmp/sft/sft_general_v5.json",
}
OUT = "/root/_sft_versions_stats.json"

stats = {}
for name, p in FILES.items():
    if not os.path.isfile(p):
        print(f"⚠️ 缺 {p}")
        continue
    rows = json.load(io.open(p, encoding="utf-8"))["sft"]
    tags = collections.Counter(r.get("tag", "?") for r in rows)
    size_gb = os.path.getsize(p) / 1e9
    alen = [len(str(r.get("answer", ""))) for r in rows[:20000]]
    stats[name] = {
        "file": os.path.basename(p),
        "path": p,
        "rows": len(rows),
        "size_gb": round(size_gb, 3),
        "tags": dict(tags.most_common()),
        "n_tags": len(tags),
        "answer_p50": sorted(alen)[len(alen) // 2] if alen else 0,
    }
    print(f"{name}: {len(rows):,} 条 · {size_gb:.2f} GB · {len(tags)} 个 tag")

json.dump(stats, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("写入", OUT)
