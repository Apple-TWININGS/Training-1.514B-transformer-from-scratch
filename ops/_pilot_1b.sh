#!/usr/bin/env bash
# 1B 预训练的 **pilot** 启动脚本（不是主跑）。
#
# 为什么先 pilot：25B token 要跑 14 天，而这四件事只有真跑 30 分钟才知道：
#   ① 峰值显存 ② 真实吞吐 ③ Muon 在 1B 是否仍领先 AdamW ④ 数据管线是否正常
# 所以这里只跑 0.3B token 一支臂（约 6–7 小时），两支臂并行 = 同一晚上拿到对照。
#
# 用法（在训练机 /root/autodl-tmp/rf 下）：
#   bash ops/_pilot_1b.sh --gpu 0 --arm muon  --tokens 0.3e9
#   bash ops/_pilot_1b.sh --gpu 1 --arm adamw --tokens 0.3e9
#
# 参数说明：
#   --gpu    放在哪张卡上（pilot 两支臂各占一张，别抢）
#   --arm    muon = Muon+AdamW 混合；adamw = 纯 AdamW（对照组）
#   --tokens token 预算（0.3e9 = 3 亿，约 6-7 小时）
set -eu

GPU=0
ARM=muon
TOKENS=0.3e9
DATA=/root/autodl-tmp/corpus-65k
OUT=/root/autodl-tmp/pilot1b

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --arm) ARM="$2"; shift 2 ;;
    --tokens) TOKENS="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "未知参数 $1"; exit 2 ;;
  esac
done

PY=/root/miniconda3/bin/python
[ -x "$PY" ] || PY=/root/miniconda3-py311/bin/python
TAG="P1B-${ARM}"
mkdir -p "$OUT"

#: 1B-A 的形状（见 docs/gpu-training/1B-预训练.md §三）
#: d=2048 / 20 层 / 16 头 / GQA 4 KV / ffn 5632（2.75）/ tie ⇒ 约 1.16B
COMMON=(
  --arch modern
  --opt "$ARM"
  --data "$DATA"
  --out-dir "$OUT"
  --tag "$TAG"
  --d 2048
  --layers 20
  --heads 16
  --kv-heads 4
  --mlp-ratio 2.75
  --tie
  --tokens "$TOKENS"
  --seq 2048
  --max-seq 2048
  --batch 8
  --grad-accum 64          #: 8×2048×64 = 1.05M token/步
  --warmup 200
  --clip 1.0
  --eval-every 250
  --eval-batches 40
  --rotate-every 2
  --keep-ckpts 1
  --seed 1337
  --device "cuda:${GPU}"
)

#: 学习率：Muon 在 1B 上没有证据，pilot 先用中间值；主跑前再做三点扫描
if [ "$ARM" = "muon" ]; then
  COMMON+=(--lr-muon 0.012 --lr-adamw 2.4e-4)
else
  COMMON+=(--lr-adamw 2.4e-4)
fi

echo "== pilot 1B · arm=$ARM · gpu=$GPU · tokens=$TOKENS =="
echo "   out=$OUT/$TAG.*  （显存/吞吐看 $OUT/$TAG.jsonl）"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
cd /root/autodl-tmp/rf
PYTHONPATH=/root/autodl-tmp/rf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PY" -u -m research.pretrain500 "${COMMON[@]}"
