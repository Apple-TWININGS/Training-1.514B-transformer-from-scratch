#!/bin/bash
# 清磁盘：先看清依赖链，再删明确安全的
set -u
T=/root/autodl-tmp

echo "════ 当前 ════"
df -h $T | tail -1

echo
echo "════ corpus-v13 的依赖链（这些不能删）════"
for d in corpus-clean corpus-v10-t050 corpus-v11 corpus-v12 zh-65k zh-new-65k corpus-smoke; do
  [ -e $T/$d ] && printf "  ✓ %-18s %s\n" "$d" "$(du -sh $T/$d 2>/dev/null | awk '{print $1}')"
done

echo
echo "════ 待确认的大项 ════"
echo "  models（33G）里前 8 项:"
ls -1 $T/models 2>/dev/null | head -8 | sed 's/^/    /'
echo "  pretrain500（12G）的检查点:"
ls -lh $T/pretrain500/*/*.pt 2>/dev/null | awk '{print "    "$5, $9}' | head -8
echo "  raw（17G）前 6 项:"
ls -1 $T/raw 2>/dev/null | head -6 | sed 's/^/    /'

echo
echo "════ 删除：明确不在依赖链上的中间产物 ════"
BEFORE=$(df --output=avail $T | tail -1)
for p in _a8 _md8 corpus-v10 corpus-v9 corpus-v6 corpus-v7 _v8work _v9work _a6work _a6work_cdc _auditC2 _auditC_cache _gate_baseline; do
  if [ -e "$T/$p" ]; then
    sz=$(du -sh "$T/$p" 2>/dev/null | awk '{print $1}')
    rm -rf "$T/$p"
    echo "  ✅ 删 $p ($sz)"
  fi
done
AFTER=$(df --output=avail $T | tail -1)
echo
echo "  释放 $(( (AFTER - BEFORE) / 1024 / 1024 )) GB"
df -h $T | tail -1

echo
echo "════ 剩余大项（需要你决定）════"
du -sh $T/* 2>/dev/null | sort -rh | head -10 | sed 's|/root/autodl-tmp/||'
