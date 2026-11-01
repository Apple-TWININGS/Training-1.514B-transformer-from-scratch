#!/bin/bash
# 查 java_residual 的残余：哪些副本还在
set -u
T=/root/autodl-tmp

echo "════ ① 原始版（_recover_java.py 产出，0.1964B）════"
ls -lh $T/corpus-clean/java_residual.bin 2>/dev/null || echo "  ✗ 不在 corpus-clean"
[ -f $T/corpus-clean/java_residual.bin ] && \
  echo "  token = $(( $(stat -c %s $T/corpus-clean/java_residual.bin) / 2 ))"

echo
echo "════ ② 各版本里的 java_residual ════"
for v in v8 v10-t050 v11 v12 v13; do
  d=$T/corpus-$v/java_residual
  if [ -d "$d" ]; then
    for f in $d/*.bin; do
      if [ -e "$f" ]; then
        tok=$(( $(stat -c %s "$(readlink -f "$f" 2>/dev/null || echo /dev/null)" 2>/dev/null || echo 0) / 2 ))
        printf "  %-14s → %s  (%s token)\n" "corpus-$v" "$(readlink "$f")" "$tok"
      else
        printf "  %-14s → **断链** %s\n" "corpus-$v" "$(readlink "$f")"
      fi
    done
  fi
done

echo
echo "════ ③ 隔离区里还有 java 相关吗 ════"
ls -lh $T/corpus-clean/_quarantine/java*.bin 2>/dev/null | awk '{print "  "$5, $9}'

echo
echo "════ ④ v8 的 java_residual 详细（v8 没被我删）════"
ls -lh $T/corpus-v8/java_residual/ 2>/dev/null | awk '{print "  "$5, $9}'

echo
echo "════ 磁盘 ════"
df -h $T | tail -1
