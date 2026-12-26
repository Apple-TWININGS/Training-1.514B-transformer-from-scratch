#!/bin/bash
echo "== 磁盘 =="
df -h / ${CKPT_DIR} 2>/dev/null | tail -3
echo "== autodl-tmp 顶层 =="
du -sh ${CKPT_DIR}/* 2>/dev/null | sort -h | tail -25
echo "== ${HOME} 顶层 =="
du -sh ${HOME}/* 2>/dev/null | sort -h | tail -12
echo "== 大文件 top40 >500M =="
find ${CKPT_DIR} -maxdepth 5 -type f -size +500M -printf "%10s %TY-%Tm-%Td %TH:%TM %p\n" 2>/dev/null | sort -n | tail -40
echo "== 旧日志 >50M =="
find ${HOME} ${CKPT_DIR} -maxdepth 3 -type f \( -name "*.log" -o -name "*.out" \) -size +50M -printf "%10s %TY-%Tm-%Td %p\n" 2>/dev/null | sort -n | tail -15
echo "== /tmp =="
du -sh /tmp/* 2>/dev/null | sort -h | tail -8
echo "== python/conda =="
which python python3 conda 2>/dev/null
ls -d /opt/conda /usr/local/miniconda3 ${HOME}/.venv ${CKPT_DIR}/Training-a-transformer-from-scratch/.venv 2>/dev/null
find / -maxdepth 4 -name "python3*" -type f 2>/dev/null | head -5
