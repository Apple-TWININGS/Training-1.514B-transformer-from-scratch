#!/bin/bash
set -u
echo '=== df ==='
df -h /root/autodl-tmp | tail -2
echo '=== top-level (all) ==='
du -sh /root/autodl-tmp/* 2>/dev/null | sort -rh
echo '=== df -i ==='
df -i /root/autodl-tmp | tail -1
