#!/bin/bash
#: 测 019 上 tar 的上传速率（60 秒采样）
f=${HOME}/_ocr_bundle.tar
[ -f "$f" ] || { echo "  文件还没出现"; exit 0; }
s1=$(stat -c %s "$f")
sleep 60
s2=$(stat -c %s "$f")
d=$((s2 - s1))
echo "  60 秒增长: $((d/1048576)) MB → 速率 $((d/60/1024)) KB/s"
echo "  当前: $(echo "scale=2; $s2/1000000000" | bc) GB / 7.50 GB"
if [ "$d" -gt 0 ]; then
  echo "  剩余预计: $(echo "scale=0; (7500000000-$s2)/($d/60)/60" | bc) 分钟"
fi
