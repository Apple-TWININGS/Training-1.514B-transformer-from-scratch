#!/bin/bash
# 只读：看 051 现在还剩什么（用户已把散装文件归到 Project / Untitled Folder，不要动）
set -u
echo '==== ${HOME} ===='
ls -la ${HOME} | head -30
echo '==== ${HOME} 目录大小 ===='
du -sh ${HOME}/*/ 2>/dev/null | sort -hr | head -12
echo '==== autodl-tmp ===='
ls -la ${CKPT_DIR} | head -20
echo '==== 盘 ===='
df -h / ${CKPT_DIR} | tail -2
