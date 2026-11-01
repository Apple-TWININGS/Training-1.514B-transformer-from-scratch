#!/bin/bash
# 取两支新臂的 SFT 数据规模与训练量（算"每对样本被看了几遍"）
set -u
D=/root/autodl-tmp/sftnb
cd "$D" || exit 1

for t in xlv16 xlv17; do
  echo "########## $t ##########"
  echo "--- 日志头 16 行（数据规模/步数通常在这里）---"
  head -16 "xl_$t.log" 2>/dev/null | sed 's/^/    /'
  echo "--- 日志尾 3 行 ---"
  tail -3 "xl_$t.log" 2>/dev/null | sed 's/^/    /'
  echo "--- 切好的 SFT 数据 ---"
  for f in "sent-$t.json" "sftXL-$t.pt"; do
    if [ -f "$f" ]; then
      printf '    %-22s %s B\n' "$f" "$(stat -c %s "$f")"
    fi
  done
  echo
done

echo "########## 语料本身（v18 / v19）##########"
for f in /root/autodl-tmp/sft-qa5-v18.json /root/autodl-tmp/sft-qa5-v19.json; do
  [ -f "$f" ] && printf '  %-34s %s B\n' "$(basename "$f")" "$(stat -c %s "$f")"
done
