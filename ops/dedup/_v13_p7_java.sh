set -u
PY=/root/miniconda3/bin/python
echo "=== 找 java_residual 的字节还在不在 ==="
for d in /root/autodl-tmp/corpus-v9 /root/autodl-tmp/corpus-v10 /root/autodl-tmp/corpus-v10-t050 /root/autodl-tmp/corpus-v11 /root/autodl-tmp/corpus-v12 /root/autodl-tmp/corpus-clean; do
  printf "%-40s " "$d"
  if [ -d "$d" ]; then echo "EXISTS"; else echo "GONE"; fi
done
echo
for p in /root/autodl-tmp/corpus-v10/java_residual/java_residual.bin /root/autodl-tmp/corpus-v10-t050/java_residual/java_residual.bin /root/autodl-tmp/corpus-v11/java_residual/java_residual.bin; do
  if [ -e "$p" ]; then echo "$(stat -Lc '%s bytes  mtime=%y' $p)  $p"; else echo "missing/dangling  $p"; fi
done
echo
echo "=== 期望: 32802240 bytes = 16,401,180 token（fp/stats.json 记录）==="
echo "=== 顶层还剩什么 ==="
ls -la /root/autodl-tmp/ | head -60
df -h /root/autodl-tmp | tail -1
