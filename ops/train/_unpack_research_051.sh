#!/bin/bash
# 051：建目录 + 解包 research 代码，确认模型代码与 tokenizer 就位
set -u
mkdir -p /root/autodl-tmp/tokenizer65k /root/repo
cd /root
if [ -f /root/research_code.tgz ]; then
  tar -xzf /root/research_code.tgz -C /root/repo
  echo "解包 research：$(find /root/repo/research -name '*.py' | wc -l) 个 py"
fi
ls -l /root/repo/config-1_5b.yaml /root/repo/research/pretrain500.py 2>/dev/null
ls -l /root/autodl-tmp/tokenizer65k/ 2>/dev/null || echo '  tokenizer 还没到'
