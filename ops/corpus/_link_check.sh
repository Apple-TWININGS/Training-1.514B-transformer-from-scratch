#!/bin/bash
#: 检查哪些老目录里的文件「只被自己引用」（links=1）——只有这些删了才真释放空间
for d in code-v20 skypile_worker corpus-clean corpus-65k corpus-add-1026 corpus-v10-t050 v19_add zh-65k corpus-md _raw_physics; do
  p="/root/autodl-tmp/$d"
  [ -d "$p" ] || continue
  t=$(du -sh "$p" 2>/dev/null | cut -f1)
  read -r n gb <<< "$(find "$p" -type f -links 1 -printf '%s\n' 2>/dev/null | awk '{s+=$1; n++} END {printf "%d %.2f", n, s/1e9}')"
  printf "  %-18s 总 %-6s · 独享 %6s 个 / %6s GB\n" "$d" "$t" "$n" "$gb"
done
echo
echo "=== 单独确认 code-v20 与 v20/code_sc 的 inode 关系 ==="
ls -i /root/autodl-tmp/code-v20/train-00000-of-00059.parquet.bin 2>/dev/null | head -1
ls -i /root/autodl-tmp/corpus-v20/code_sc/train-00000-of-00059.parquet.bin 2>/dev/null | head -1
