#!/bin/bash
# 002 night8：平衡工具大臂 → 与 305 融合测试 → unknown-only 抗幻觉专臂
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等 night7b（8K theta100k）收口"
for i in $(seq 1 900); do [ -f /root/_night7b.done ] && break; sleep 60; done

N1=balance-tool-b100-lr2.5e-6
ST=$(cat /root/autodl-tmp/_balance_tool_steps.txt 2>/dev/null || echo 10563)
echo "== [$(date '+%F %T')] 平衡工具大臂：177354 行 / ${ST} 步 / lr 2.5e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/ladder_balance_tool.jsonl --out "$C/sft_${N1}.pt" --steps "$ST" \
  --pack 1 --batch 8 --seq 1024 --log-every 200 --lr 2.5e-6 --warmup 100 > /root/_sft_${N1}.log 2>&1
echo "  train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N1}.pt" \
  --out "$E/board/sft_${N1}_610.jsonl" > /root/_eval_${N1}_610.log 2>&1
echo "  610 rc=$?"
touch /root/_balance_tool.done

echo "== [$(date '+%F %T')] 融合测试：0.7×balance-tool + 0.3×safety-305"
$PY ops/eval/_soup_merge.py --ckpts "$C/sft_${N1}.pt" "$C/sft_safety-boost-b100-lr1e-6.pt" \
  --weights 0.7,0.3 --out "$C/sft_soup_bal-tool-safety7030.pt" > /root/_soup_bal_merge.log 2>&1
echo "  merge rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_soup_bal-tool-safety7030.pt" \
  --out "$E/board/sft_soup_bal-tool-safety7030_610.jsonl" > /root/_eval_soup_bal_610.log 2>&1
echo "  610 rc=$?"
touch /root/_soup_bal.done

N2=unknown-only-b100-lr2e-6
US=$(cat /root/autodl-tmp/_unknown_only_steps.txt 2>/dev/null || echo 300)
echo "== [$(date '+%F %T')] unknown-only 专臂：761 行 / ${US} 步 / lr 2e-6（从 safety-305 起）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/sft_safety-boost-b100-lr1e-6.pt" \
  --sft /root/autodl-tmp/ladder_unknown_only.jsonl --out "$C/sft_${N2}.pt" --steps "$US" \
  --pack 1 --batch 8 --seq 1024 --log-every 50 --lr 2e-6 --warmup 30 > /root/_sft_${N2}.log 2>&1
echo "  train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N2}.pt" \
  --out "$E/board/sft_${N2}_610.jsonl" > /root/_eval_${N2}_610.log 2>&1
echo "  610 rc=$?"
touch /root/_unknown_only.done
touch /root/_night8.done
echo "== [$(date '+%F %T')] night8 全部完成"
