#!/bin/bash
# 019 清盘：删「002 上有副本」或「可重新下载」的东西。
# 已核对：019 独有的 217 个文件（pretrain500 / _archived_evidence）已于 2026-10-30 搬到 010:/root/autodl-tmp/from-019/（两端 192 文件、4.8G+163M 一致）。
set -u
T=/root/autodl-tmp
echo '=== 删前 df ==='
df -h $T | tail -1
BEFORE=$(df --output=used -BG $T | tail -1 | tr -dc '0-9')

for d in code-v20 raw019 arms pretrain500 corpus-add-1026 corpus-md _hf_models \
         v19_add train_cache data _archived_evidence _up public-domain rf evrepo \
         _mv_test; do
  p="$T/$d"
  if [ -e "$p" ]; then
    sz=$(du -sh "$p" 2>/dev/null | cut -f1)
    echo "  删除 $p ($sz)"
    rm -rf "$p"
  fi
done
echo '  删除 sft-qa5-*.json 与 stage2*-tool.json'
rm -f $T/sft-qa5-*.json $T/stage2-tool.json $T/stage2b-tool.json $T/stage2c-tool.json

echo '=== 删后 ==='
df -h $T | tail -1
echo '=== 剩余顶层 ==='
du -sh $T/* 2>/dev/null | sort -hr | head -20
echo '=== 总占用 ==='
du -sh $T 2>/dev/null | tail -1
AFTER=$(df --output=used -BG $T | tail -1 | tr -dc '0-9')
echo "释放约 $((BEFORE-AFTER)) GB"
