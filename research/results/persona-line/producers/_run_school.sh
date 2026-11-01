#!/bin/bash
# 跑小学常识测评：r24b（250M 参考）/ r31b（250M 最新）/ xlv2（XL-SFT）
R=/root/autodl-tmp/Training-a-transformer-from-scratch
D=/root/autodl-tmp/sft250m
cd $R || exit 1

echo "══ 闸：GPU 空着吗 ══"
pgrep -af '^/root/miniconda3/bin/python3\.12 -u -m research\.sft_eos train' && { echo "  ✗ 有训练"; exit 3; }
pgrep -af '^/root/miniconda3/bin/python3\.12 -u _eval' && { echo "  ✗ 有评测"; exit 3; }
nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader | sed 's/^/  GPU /'

echo
echo "══ 题库就位 ══"
wc -l /root/autodl-tmp/_school_exam.jsonl
head -2 /root/autodl-tmp/_school_exam.jsonl

echo
echo "══ 跑三臂（176 题 × 3 臂，n=64，约 15 分钟）══"
PYTHONUNBUFFERED=1 /root/miniconda3/bin/python3.12 -u /root/autodl-tmp/_eval_school.py \
  --stage r24b=$D/sft250m-r24b.pt \
  --stage r31b=$D/sft250m-r31b.pt \
  --stage xlv2=$D/sftXL-v2.pt \
  --n 64 --device cuda:0 --out $D/exam-school.json 2>&1 | tail -160
echo "[school] done $(date -Iseconds)"
