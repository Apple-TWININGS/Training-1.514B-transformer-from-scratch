#!/bin/bash
# 051：确认卡与盘（用户说 051 现在有卡了）
set -u
echo '== GPU =='
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader
echo '== torch =='
/root/miniconda3/bin/python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
echo '== 盘 =='
df -BG /root/autodl-tmp / | tail -n +2
echo '== 已有文件 =='
ls -l /root/repo/ops/train/_smoke_1b_051.py 2>/dev/null
ls /root/autodl-tmp/tokenizer65k/ 2>/dev/null
ls /root/autodl-tmp/handoff/ 2>/dev/null
