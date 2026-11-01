#!/bin/bash
# 看 v9 / v10 的 manifest 关键字段，并决定 corpus-current 指哪个
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python

$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
for v in ("v8", "v9", "v10"):
    p = T / f"corpus-{v}" / "manifest.json"
    if not p.is_file():
        print(f"{v}: 没有 manifest")
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 70)
    print(f"**corpus-{v}**")
    print(f"  profile      = {len(m['profiles'])}")
    print(f"  总 token     = {m['total_train_tokens']/1e9:.4f}B")
    for k in ("dedup_checked", "dedup_method", "dedup_removed_tokens",
              "dedup_residual_rate"):
        val = m.get(k, "（无）")
        s = str(val)
        print(f"  {k:20s} = {s[:150]}")
PY

echo
echo "════ 磁盘 ════"
df -h $T | tail -1
echo
echo "════ 各版本占用 ════"
for v in v7 v8 v9 v10; do
  [ -d $T/corpus-$v ] && printf "  %-12s %s\n" "corpus-$v" "$(du -sh $T/corpus-$v 2>/dev/null | awk '{print $1}')"
done
