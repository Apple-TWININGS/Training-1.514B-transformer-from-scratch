#!/bin/bash
set -u
echo "=== host ==="; hostname; nproc; free -g | head -2
echo "=== gpu ==="; (nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi')
echo "=== df ==="; df -h | grep -Ev 'tmpfs|overlay|shm' | head -8
echo "=== home/tmp ==="; du -sh /root/autodl-tmp/* 2>/dev/null | sort -rh | head -8
echo "=== tools ==="; command -v rsync sshpass python3 /root/miniconda3/bin/python 2>/dev/null
echo "=== net ==="; timeout 8 curl -sI https://huggingface.co | head -1 || echo 'no hf'
