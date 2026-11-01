#!/bin/bash
# ============================================================================
#  M500：500M 单条、新配方（seq 2048→4096 / 三段课程 / 10B token / 多体裁配比）
#  ============================================================================
#  用户 2026-10-17 决定：不跑老配方、不跑对照矩阵，只要一条"最优解"模型。
#  依据：500M × 20 = 10B（Chinchilla）；语料 13.25B ⇒ 10B 只占 0.76 遍，不重复。
#
#  执行顺序（每步都可能拒绝启动）：
#    ① 停 A1c/A2c 与队列（改用新配方）
#    ② 现读课程表文件（不许手写）
#    ③ 预检闸
#    ④ 冒烟：**seq 4096** 跑 ~24 步，量 peak_gb（B1 当年只跑到 820 步，4096 没实测过）
#       超过 74GB ⇒ 自动退回 3072，不硬上
#    ⑤ 正式起 M500（GPU0）
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
R=$T/Training-a-transformer-from-scratch
OUT=$T/pretrain500
LOG=$T/_M500.log
CURF=$T/_m500_curriculum.txt
TOK=10e9
PEAK_CAP=74

say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G'; }
arm_pids() { pgrep -f 'pretrain500 .*--tag M500' || true; }

say "===== M500 启动流程 · 盘 $(free_gb)G ====="

#: ---- ① 停旧任务 ----
say "① 停 A1c/A2c 与队列（改跑新配方）"
for p in $(pgrep -f '^bash /root/autodl-tmp/_queue_a1c_v2.sh$' || true); do kill "$p" && say "   queue killed $p"; done
sleep 2
for p in $(pgrep -f 'pretrain500 .*--tag A(1|2)c' || true); do kill "$p" && say "   arm killed $p"; done
sleep 8
LEFT=$(pgrep -fc 'pretrain500 .*--tag A(1|2)c' || echo 0)
say "   A1c/A2c 剩 $LEFT 条"
[ "$LEFT" = 0 ] || { for p in $(pgrep -f 'pretrain500 .*--tag A(1|2)c'); do kill -9 "$p"; done; sleep 4; }
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/     /' | tee -a "$LOG"

#: ---- ② 课程表 ----
say "② 读课程表（现读文件，不许手写）"
[ -s "$CURF" ] || { say "✗ 课程表不存在，先跑 _build_m500_curriculum.py"; exit 3; }
CUR=$(cat "$CURF")
say "   长度 ${#CUR} · 段数 $(echo "$CUR" | tr ';' '\n' | wc -l)"
echo "$CUR" | tr ';' '\n' | cut -c1-150 | sed 's/^/     /' | tee -a "$LOG"

#: ---- ③ 预检 ----
say "③ 预检闸"
cd "$R" || { say "✗ 进不去 $R"; exit 4; }
bash "$T/_preflight.sh" pretrain --tag M500 --data "$T/corpus-65k" --gpu 0 --need-gb 70 \
  --tokens 10000000000 2>&1 | tail -22 | sed 's/^/     /' | tee -a "$LOG"
PF=${PIPESTATUS[0]}
[ "$PF" = 0 ] || { say "❌ 预检没过 ⇒ 不起"; exit 5; }
say "   ✅ 预检通过"

#: ---- ④ 冒烟：seq 4096 显存 ----
say "④ 冒烟：seq 4096 跑 24 步，量峰值显存"
rm -rf $T/_smoke4096
CUDA_VISIBLE_DEVICES=0 timeout 900 $PY -u -m research.pretrain500 \
  --arch modern --opt muon --tag M500smoke --seed 1337 \
  --data "$T/corpus-65k" --out-dir $T/_smoke4096 \
  --tokens 1600000 --seq 4096 --max-seq 4096 --seq-schedule "0.0:4096" \
  --batch 8 --grad-accum 4 --warmup 50 --min-ratio 0.1 --clip 1.0 \
  --eval-every 100000 --eval-batches 4 --log-every 5 --ckpt-every 100000 \
  > $T/_M500smoke.log 2>&1
SMRC=$?
PEAK=$($PY - "$T/_smoke4096/M500smoke.jsonl" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); peak = 0.0
if p.is_file():
    for l in p.read_text(encoding="utf-8").splitlines():
        try: r = json.loads(l)
        except Exception: continue
        peak = max(peak, float(r.get("peak_gb") or 0))
print(f"{peak:.1f}")
PY
)
say "   冒烟 rc=$SMRC · peak=${PEAK}GB（上限 ${PEAK_CAP}GB）"
#: 别用 bc（这台没装 ⇒ 会静默返回 0 ⇒ 冒烟白做）。awk 一定有。
OVER=$(awk -v p="$PEAK" -v c="$PEAK_CAP" 'BEGIN{print (p>c)?1:0}')
if [ "$SMRC" != 0 ] || [ "$OVER" = "1" ]; then
  say "   ⚠️ 4096 撑不住 ⇒ 退到 3072（0.85 处）"
  SEQSPEC="0.0:2048;0.85:3072"
  MAXSEQ=3072
  tail -5 $T/_M500smoke.log | sed 's/^/       /' | tee -a "$LOG"
else
  say "   ✅ 4096 可以（峰值 ${PEAK}GB ≤ ${PEAK_CAP}GB）"
  SEQSPEC="0.0:2048;0.8:4096"
  MAXSEQ=4096
fi
rm -rf $T/_smoke4096

#: ---- ⑤ 起 M500 ----
say "⑤ 起 M500（GPU0，单条）· seq $(echo $SEQSPEC) · max-seq $MAXSEQ · tokens $TOK"
cd "$R" || exit 6
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY -u -m research.pretrain500 \
  --arch modern --opt muon --tag M500 --seed 1337 \
  --data "$T/corpus-65k" --out-dir "$OUT" --tokens "$TOK" \
  --curriculum "$CUR" \
  --seq 2048 --max-seq "$MAXSEQ" --seq-schedule "$SEQSPEC" \
  --batch 8 --grad-accum 4 --d 1280 --layers 24 --heads 16 --kv-heads 4 --mlp-ratio 2.7 \
  --warmup 500 --min-ratio 0.1 --clip 1.0 \
  --eval-every 1000 --eval-batches 0 --log-every 20 --ckpt-every 500 \
  > $T/_M500run.log 2>&1 < /dev/null &

sleep 120
say "   进程数：$(pgrep -fc 'pretrain500 .*--tag M500 --seed' || echo 0)"
say "   日志头（配方自报）："
head -40 $T/_M500run.log 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
say "   最新一步："
tail -1 $OUT/M500.jsonl 2>/dev/null | cut -c1-220 | sed 's/^/     /' | tee -a "$LOG"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/     /' | tee -a "$LOG"
say "===== M500 已起 · 盘 $(free_gb)G ====="
