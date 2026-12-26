#!/bin/bash
# 先用已完成的 profile 合成一版 v21 配额/掩码，验证管线（缺的会列出来）
set -u
${HOME}/miniconda3/bin/python -u ${HOME}/_v21_masks.py --root ${HOME}/qfull --out ${HOME}/v21 --partial
echo '== 产物 =='
ls -l ${HOME}/v21/ | head
du -sh ${HOME}/v21/masks 2>/dev/null
