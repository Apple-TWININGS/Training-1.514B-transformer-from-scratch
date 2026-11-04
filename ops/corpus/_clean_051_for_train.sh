#!/bin/bash
# 删 051 上已确认搬到 010 的目录（用户 m03046 明确授权：「确认代码都在 然后删掉」）。
# 核验记录：
#   17 个数据目录 —— 文件数与字节逐一对上（见 _ver_051_010.sh 输出）
#   仓库 —— 010 已有的基础上，把 051 独有且 010 缺的 206 个代码/文本文件搬到
#           /root/autodl-tmp/from-051/repo-uniq/（清单 md5 一致 f0dc3210…）；剩 293 个独有文件里
#           只有 4 个旧 run 权重（170acf62cc8c0ac8.pt/.best.pt、f3776979be55bb88.pt、5bb19dbc4c31875e.pt，
#           共 4.5G）和 char-of-wiki330m 的分词缓存不搬，随本目录删除。
#   corpus-md —— 010 顶层已有同一份（19/19 文件、051 独有 0）
set -u
T=/root/autodl-tmp
echo '=== 删前 ==='
df -h $T | tail -1
du -sh $T 2>/dev/null
for d in data _lesson9 k12-task _round posttrain-sft-notes posttrain posttrain-classics \
         posttrain-classics2 sft-bulk sft-lr15 sft-eos sft-eos-a15 repeat-cpt baseline-smoke \
         hf fenv tok Training-a-transformer-from-scratch corpus-md; do
  if [ -e "$T/$d" ]; then
    echo "  删 $T/$d ($(du -sh $T/$d 2>/dev/null | cut -f1))"
    rm -rf "$T/$d"
  fi
done
echo '=== 删后 ==='
df -h $T | tail -1
echo "总占用 $(du -sh $T 2>/dev/null | cut -f1) · 文件数 $(find $T -type f 2>/dev/null | wc -l)"
echo '=== 剩余顶层（前 20）==='
du -sh $T/* 2>/dev/null | sort -hr | head -20
