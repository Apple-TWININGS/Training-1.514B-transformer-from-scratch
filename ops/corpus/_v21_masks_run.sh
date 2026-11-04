#!/bin/bash
# 先用已完成的 profile 合成一版 v21 配额/掩码，验证管线（缺的会列出来）
set -u
/root/miniconda3/bin/python -u /root/_v21_masks.py --root /root/qfull --out /root/v21 --partial
echo '== 产物 =='
ls -l /root/v21/ | head
du -sh /root/v21/masks 2>/dev/null
