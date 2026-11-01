#!/bin/bash
# 清磁盘：删掉已无用的中间产物，然后列出还能补语料的候选
set -u
T=/root/autodl-tmp

echo "════ 清理前 ════"
df -h $T | tail -1 | sed 's/^/  /'
du -sh $T/_gate_baseline $T/corpus-clean/_quarantine $T/corpus-v8 $T/corpus-v9 $T/corpus-v10 2>/dev/null | sed 's/^/  /'

echo
echo "════ ① 删 _gate_baseline（3.5G，闸已降级为报告工具，不再需要基准语料）════"
if [ -d $T/_gate_baseline ]; then
  sz=$(du -sh $T/_gate_baseline | awk '{print $1}')
  rm -rf $T/_gate_baseline
  echo "  ✅ 删了 $sz"
fi

echo
echo "════ ② 删大体积中间产物（.npy / 临时 raw）════"
for p in $T/_auditC2 $T/_auditC_cache $T/_v8work $T/_v9work $T/_a6work $T/_a6work_cdc; do
  if [ -d "$p" ]; then
    sz=$(du -sh "$p" 2>/dev/null | awk '{print $1}')
    rm -rf "$p"
    echo "  ✅ 删了 $p ($sz)"
  fi
done
echo "  大 .npy 文件（>100M）:"
find $T -maxdepth 2 -name '*.npy' -size +100M 2>/dev/null | head -10 | while read f; do
  sz=$(du -h "$f" | awk '{print $1}')
  echo "    $sz  $f"
done

echo
echo "════ 清理后 ════"
df -h $T | tail -1 | sed 's/^/  /'

echo
echo "════ 可补语料的候选 ════"
echo "  ── A. corpus-md 的 8 个未用分类（MNBVC，已过滤源）──"
for d in $T/corpus-md/*/; do
  n=$(basename $d)
  [ "$n" = "paper" ] && continue
  sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
  files=$(ls -1 $d/*.jsonl.gz 2>/dev/null | wc -l)
  printf "    %-12s %8s  %2d files\n" "$n" "$sz" "$files"
done

echo "  ── B. corpus-65k 里未参与过滤的 profile ──"
for d in $T/corpus-65k/*/; do
  n=$(basename $d)
  tot=$(find "$d" -name '*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
  [ "$tot" -eq 0 ] && continue
  mb=$((tot / 2000000))
  printf "    %-16s %6dM token\n" "$n" "$mb"
done | sort -k2 -rn | head -14

echo "  ── C. 隔离区（可减残差捞回）──"
for f in $T/corpus-clean/_quarantine/*.bin; do
  [ -f "$f" ] || continue
  mb=$(( $(stat -c %s "$f") / 2000000 ))
  printf "    %-20s %6dM token\n" "$(basename $f .bin)" "$mb"
done
