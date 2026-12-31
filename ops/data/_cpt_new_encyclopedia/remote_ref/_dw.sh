#!/bin/bash
# ① zh.wikipedia 完整 dump 下载（后台）
set -u
D=/root/autodl-tmp/dl/zhwiki
mkdir -p "$D"
cd "$D" || exit 1

echo "=== 可用文件 ==="
curl -s -m 40 "https://dumps.wikimedia.org/zhwiki/latest/" 2>/dev/null \
 | grep -o 'zhwiki-latest-pages-articles[a-z0-9.-]*\.bz2' | sort -u | head -8

echo
echo "=== 选主 dump 并下载 ==="
F=zhwiki-latest-pages-articles.xml.bz2
if [ -f "$F" ] && [ "$(stat -c %s "$F")" -gt 500000000 ]; then
  echo "  已有 $F ($(du -h "$F" | cut -f1))"
else
  setsid nohup bash -c "cd $D && curl -sL --retry 3 -m 7200 -o $F https://dumps.wikimedia.org/zhwiki/latest/$F && echo 下载完成 $(du -h $F | cut -f1)" > /root/_zhdump.log 2>&1 < /dev/null &
  echo "  已启动（/root/_zhdump.log）"
fi
sleep 25
echo "  当前: $(du -sh "$D" 2>/dev/null | cut -f1)"
tail -2 /root/_zhdump.log 2>/dev/null
