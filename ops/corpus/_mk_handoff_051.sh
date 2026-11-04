#!/bin/bash
# 051：建 handoff 目录（给另一个 Agent 取清单/约定）
set -u
mkdir -p /root/autodl-tmp/handoff/out /root/autodl-tmp/handoff/claimed
ls -l /root/autodl-tmp/handoff
df -BG /root/autodl-tmp | tail -1
