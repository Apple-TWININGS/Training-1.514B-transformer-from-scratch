#!/bin/bash
set -u
df -h ${CKPT_DIR} | tail -1
du -sh ${CKPT_DIR}/* 2>/dev/null | sort -rh | head -22
