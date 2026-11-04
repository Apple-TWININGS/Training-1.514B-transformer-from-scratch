#!/bin/bash
set -u
df -h /root/autodl-tmp | tail -1
du -sh /root/autodl-tmp/* 2>/dev/null | sort -rh | head -22
