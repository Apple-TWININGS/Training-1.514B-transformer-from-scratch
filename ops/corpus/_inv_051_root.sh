#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
echo '════ 051 /root/xlarchive 概览 ════'
du -sh /root/xlarchive; find /root/xlarchive -maxdepth 1 -mindepth 1 | head -20
echo '--- 内容 ---'
du -sh /root/xlarchive/* 2>/dev/null | sort -hr | head -25
echo '--- 文件数 ---'
find /root/xlarchive -type f | wc -l
echo '════ 051 /root/det_check ════'
du -sh /root/det_check; find /root/det_check -maxdepth 1 -mindepth 1 | head -10
echo '════ 051 /root/farr, tf-logs ════'
ls -la /root/farr /root/tf-logs 2>/dev/null | head -12
echo '════ 010 是否已有 xlarchive / det_check ════'
R 'ls -d /root/xlarchive /root/det_check 2>/dev/null || echo "(010 没有)"; df -BG /root/autodl-tmp | tail -1; df -BG / | tail -1'
