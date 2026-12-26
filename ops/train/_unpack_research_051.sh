#!/bin/bash
# 051：建目录 + 解包 research 代码，确认模型代码与 tokenizer 就位
set -u
mkdir -p ${CKPT_DIR}/tokenizer65k ${HOME}/repo
cd ${HOME}
if [ -f ${HOME}/research_code.tgz ]; then
  tar -xzf ${HOME}/research_code.tgz -C ${HOME}/repo
  echo "解包 research：$(find ${HOME}/repo/research -name '*.py' | wc -l) 个 py"
fi
ls -l ${HOME}/repo/config-1_5b.yaml ${HOME}/repo/research/pretrain500.py 2>/dev/null
ls -l ${CKPT_DIR}/tokenizer65k/ 2>/dev/null || echo '  tokenizer 还没到'
