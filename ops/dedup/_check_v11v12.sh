#!/bin/bash
# 看 v11（corpus-md 8 类）和 v12（ML 知识）的 manifest，判断怎么合并
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python

$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
for v in ("v10-t050", "v11", "v12"):
    p = T / f"corpus-{v}" / "manifest.json"
    if not p.is_file():
        print(f"{v}: 无 manifest"); continue
    m = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 74)
    print(f"**corpus-{v}**  {len(m['profiles'])} profile · "
          f"{m['total_train_tokens']/1e9:.4f}B token")
    print(f"  dedup_residual_rate = {str(m.get('dedup_residual_rate','（无）'))[:110]}")
    #: 新增 profile（对比 v10-t050）
    base = json.loads((T / "corpus-v10-t050" / "manifest.json").read_text(encoding="utf-8"))
    new = sorted(set(m["profiles"]) - set(base["profiles"]))
    if new:
        print(f"  新增 profile ({len(new)}):")
        for n in new:
            print(f"    {n:14s} {m['profiles'][n]['train_tokens']/1e6:9.1f}M token")
PY

echo
echo "=== 磁盘 ==="
df -h $T | tail -1
echo "=== 各版本占用 ==="
for v in corpus-v10-t050 corpus-v11 corpus-v12; do
  [ -d $T/$v ] && printf "  %-18s %s\n" "$v" "$(du -sh $T/$v 2>/dev/null | awk '{print $1}')"
done
