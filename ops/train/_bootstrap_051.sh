#!/bin/bash
# 051 训练机 bootstrap：克隆仓库 + 装环境检查 + 落 config/tokenizer
set -u
echo '== GPU =='
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo '(无 GPU)'
echo '== python/torch =='
/root/miniconda3/bin/python -c "import sys, torch; print('py', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -2
echo '== 外网能不能到 GitHub =='
curl -sS -m 20 -o /dev/null -w 'github %{http_code}\n' https://github.com/ 2>&1 | tail -1
echo '== 克隆仓库 =='
cd /root
if [ -d /root/repo/.git ]; then
  cd /root/repo && git fetch --depth 1 origin main 2>&1 | tail -2 && git reset --hard origin/main 2>&1 | tail -1
else
  git clone --depth 1 https://github.com/Apple-TWININGS/Training-a-transformer-from-scratch.git /root/repo 2>&1 | tail -3
fi
echo '== 结果 =='
ls /root/repo 2>/dev/null | head -12
cd /root/repo 2>/dev/null && git log --oneline -1
echo '== 盘 =='
df -h /root/autodl-tmp | tail -1
