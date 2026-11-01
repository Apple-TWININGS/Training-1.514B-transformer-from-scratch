#!/bin/bash
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python

echo "===== ① 撤掉结构坏掉的 tool2（目录 + manifest 条目）====="
$PY - <<'PY'
import json, pathlib, shutil
T = pathlib.Path("/root/autodl-tmp")
d = T / "corpus-65k" / "tool2"
if d.is_dir():
    n = sum(f.stat().st_size for f in d.glob("*.bin"))
    shutil.rmtree(d)
    print(f"  删目录 {d} （释放 {n/1e6:.0f} MB）")
p = T / "corpus-65k" / "manifest.json"
m = json.loads(p.read_text(encoding="utf-8"))
if m["profiles"].pop("tool2", None):
    tot = sum(v["train_tokens"] for v in m["profiles"].values())
    m["total_train_tokens"] = tot; m["total_bytes"] = tot * 2
    m["mix_actual"] = {k: round(v["train_tokens"] / max(tot, 1), 4) for k, v in m["profiles"].items()}
    p.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  manifest 已回滚 ⇒ {tot/1e9:.3f}B / {len(m['profiles'])} 路")
else:
    print("  manifest 里本来就没有 tool2")
shutil.rmtree(T / "corpus-raw" / "tool2", ignore_errors=True)
PY

echo
echo "===== ② 用修好的脚本重做（只换参数值，结构键不动，并自检函数名集合）====="
$PY -u $T/_aug_tool2.py 2>&1 | tail -8 | sed 's/^/  /'

echo
echo "===== ③ 抽查 4 条 + 全量结构自检 ====="
$PY - <<'PY'
import pathlib, re, zstandard as zstd
p = pathlib.Path("/root/autodl-tmp/corpus-raw/tool2/part-00000.txt.zst")
NAME_RE = re.compile(r'"name"\s*:\s*"([^"]{1,60})"')
docs = []
with p.open("rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
    buf = b""
    while True:
        c = r.read(4 << 20)
        if not c: break
        parts = (buf + c).split(b"\n"); buf = parts.pop()
        for q in parts:
            s = q.decode("utf-8", "replace").strip()
            if s: docs.append(s)
        if len(docs) > 5000: break
print(f"  抽样 {len(docs)} 条")
bad = [s for s in docs if not NAME_RE.search(s)]
print(f"  没有任何 \"name\" 字段的（原始就没有函数签名的）：{len(bad)} 条")
#: 结构键被换掉的特征：出现 "name": "<中文或说明句>"
weird = [s for s in docs if re.search(r'"name"\s*:\s*"[^"]*(?:currency|The |the |的一个|请)', s)]
print(f"  \"name\" 值可疑的：{len(weird)} 条")
for i, s in enumerate(docs[:4]):
    print(f"  [{i+1}] {s[:230]}")
PY

echo
echo "===== ④ 追加成 tool2 ====="
$PY -u $T/_append_tok65k.py --profile tool2 \
  --shards $T/corpus-raw/tool2/part-00000.txt.zst \
  --caps tool2:300000000 --threads 12 2>&1 | tail -6 | sed 's/^/  /'

echo
echo "===== ⑤ 核对 ====="
$PY - <<'PY'
import json, pathlib
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
P = m["profiles"]
for k in ("tool", "tool2"):
    v = P.get(k) or {}
    print(f"  {k:8} {v.get('train_tokens',0)/1e6:8.1f}M token")
tot = sum(v["train_tokens"] for v in P.values())
print(f"  合计 {tot/1e9:.3f}B · {len(P)} 路")
PY
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
df -h $T | tail -1