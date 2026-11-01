#!/bin/bash
set -u
T=/root/autodl-tmp

echo "════ models 各子目录 ════"
for d in $T/models/*/; do
  [ -d "$d" ] || continue
  sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
  printf "  %-44s %6s\n" "$(basename "$d")" "$sz"
done

echo
echo "════ 权重文件 top 15（按大小）════"
find $T/models -maxdepth 3 -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.gguf' -o -name '*.pt' \) -printf '%s %p\n' 2>/dev/null \
  | sort -rn | head -15 \
  | awk '{printf "  %7.2f GB  %s\n", $1/1e9, $2}'
