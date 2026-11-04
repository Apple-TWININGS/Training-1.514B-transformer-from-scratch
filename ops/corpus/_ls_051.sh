#!/bin/bash
# 只读：看 051 现在还剩什么（用户已把散装文件归到 Project / Untitled Folder，不要动）
set -u
echo '==== /root ===='
ls -la /root | head -30
echo '==== /root 目录大小 ===='
du -sh /root/*/ 2>/dev/null | sort -hr | head -12
echo '==== autodl-tmp ===='
ls -la /root/autodl-tmp | head -20
echo '==== 盘 ===='
df -h / /root/autodl-tmp | tail -2
