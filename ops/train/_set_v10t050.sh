#!/bin/bash
# 切 corpus-current 到 v10-t050（8.567B / R1 2.0086%，比 v10 的 2.2299% 好）
set -u
T=/root/autodl-tmp
for v in corpus-v10-t050 corpus-v10 corpus-v9; do
  [ -f $T/$v/manifest.json ] && echo "  ✓ $v 有 manifest"
done

ln -sfn $T/corpus-v10-t050 $T/corpus-current
echo "corpus-current -> $(readlink $T/corpus-current)"
echo
/root/miniconda3/bin/python - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
p = T / "corpus-v10-t050" / "manifest.json"
m = json.loads(p.read_text(encoding="utf-8"))
print("=== corpus-v10-t050 ===")
print(f"  profile = {len(m['profiles'])}")
print(f"  token   = {m['total_train_tokens']/1e9:.4f}B")
for k in ("dedup_checked", "dedup_removed_tokens", "dedup_residual_rate"):
    print(f"  {k:22s} = {str(m.get(k, '（无）'))[:120]}")
PY

echo
echo "=== 磁盘 ==="
df -h $T | tail -1
echo "=== 各版本占用 ==="
for v in corpus-v8 corpus-v9 corpus-v10 corpus-v10-t050; do
  [ -d $T/$v ] && printf "  %-18s %s\n" "$v" "$(du -sh $T/$v 2>/dev/null | awk '{print $1}')"
done
