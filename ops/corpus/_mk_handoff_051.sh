#!/bin/bash
# 051：建 handoff 目录（给另一个 Agent 取清单/约定）
set -u
mkdir -p ${CKPT_DIR}/handoff/out ${CKPT_DIR}/handoff/claimed
ls -l ${CKPT_DIR}/handoff
df -BG ${CKPT_DIR} | tail -1
