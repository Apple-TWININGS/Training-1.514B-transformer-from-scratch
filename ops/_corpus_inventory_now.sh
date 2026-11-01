#!/bin/bash
# 语料台账：每路 token 数 / 片数 / 占比，以及小说那几路到底是什么
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python

echo "===== corpus-65k manifest ====="
cat $T/corpus-65k/manifest.json 2>/dev/null | head -60
echo
echo "===== 每路 token / 片数 / 盘占 ====="
$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
m = json.loads((T / "corpus-65k" / "manifest.json").read_text(encoding="utf-8"))
prof = m.get("profiles") or {}
tot = sum(v.get("train_tokens", 0) for v in prof.values()) or 1
print(f"  {'profile':14} {'train_tokens':>14} {'占比':>7} {'片数':>5} {'磁盘':>8}  来源字段")
rows = []
for k, v in prof.items():
    d = T / "corpus-65k" / k
    du = sum(f.stat().st_size for f in d.glob("*.bin")) if d.is_dir() else 0
    rows.append((v.get("train_tokens", 0), k, len(v.get("shards") or []), du, v))
for tok, k, ns, du, v in sorted(rows, reverse=True):
    extra = {kk: vv for kk, vv in v.items() if kk not in ("train_tokens", "shards")}
    print(f"  {k:14} {tok:14,} {tok/tot*100:6.2f}% {ns:5} {du/1e9:7.2f}G  {json.dumps(extra, ensure_ascii=False)[:90]}")
print(f"  {'合计':14} {tot:14,}  100.00%")
PY
echo
echo "===== 语料来源脚本 / 抓取清单里的小说部分 ====="
ls -la $T/*.py 2>/dev/null | grep -iE "corpus|src|novel" | head -10
echo "--- _corpus_src.py 里的 profile 定义（novel 相关）---"
grep -nE "novel|小说|genre|分类|题材" $T/_corpus_src.py 2>/dev/null | head -40
echo
echo "===== 盘 ====="
df -h $T | tail -1
du -sh $T/corpus-65k 2>/dev/null
