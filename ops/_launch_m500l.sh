#!/bin/bash
# ============================================================================
#  M500L：第二条腿（legacy / AdamW）· 与 M500 **同一套新配方**
#  ============================================================================
#  用户 2026-10-17：「500M×10Btokens 2 个臂交作业是足够了……只是 A2c 偏科厉害，想要更好的」
#  ⇒ 两条臂吃同一份 22 路语料 + 同一课程表 + 同一 seq 计划 + 同预算 10B，
#    唯一差别是**架构/优化器**（modern+Muon ↔ legacy+AdamW），这才是能写进报告的对照。
#
#  与 M500 的唯一差别：
#    --arch legacy --opt adamw（L26 / GELU / 未绑权重 / 学习式位置编码）
#  其余（课程表、seq 2048→4096、batch 8×accum 4、warmup 500、clip 1.0、seed 1337、
#  eval 跑满、ckpt-every 500）**逐字相同** —— 不许出现第二份配方。
#
#  冒烟：seq 4096 先跑 24 步量峰值（legacy 是 L26，比 modern 多两层，必须自己量）。
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
R=$T/Training-a-transformer-from-scratch
OUT=$T/pretrain500
LOG=$T/_M500L.log
CURF=$T/_m500_curriculum.txt
TOK=10e9
PEAK_CAP=74

say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G'; }

say "===== M500L 启动流程 · 盘 $(free_gb)G ====="

#: ---- ⓪ 单实例守卫（不许起第二条 M500L）----
#: ⚠️ 不能写 `$(pgrep -c ... || echo 0)`：pgrep 没匹配时返回 1 且**已经打印了 0**，
#:    `echo 0` 再接一个 ⇒ 变量变成 "0\n0" ⇒ 守卫永远判"在跑"。
#: ⚠️ 必须锚定到**真的训练进程**（以 python 可执行文件开头）。
#:    原来写 `pgrep -f 'pretrain500 .*--tag M500L'`，会匹配到调用方自己的 bash -c 包装
#:    （包装的命令行里含这段模式），于是守卫永远判"已在跑"，脚本直接退出。
ML_PAT='^/[^ ]*/bin/python -u -m research\.pretrain500 .*--tag M500L'
N=$(pgrep -fc "$ML_PAT" 2>/dev/null); N=${N:-0}
if [ "$N" -gt 0 ]; then say "⚠️ 已有 $N 条 M500L 在跑 ⇒ 不重复起"; pgrep -af "$ML_PAT" | sed 's/^/     /'; exit 0; fi

#: ---- ① 课程表 ----
[ -s "$CURF" ] || { say "✗ 课程表不在"; exit 3; }
CUR=$(cat "$CURF")
say "① 课程表 ${#CUR} 字符（与 M500 同一份文件）"

#: ---- ② 预检（GPU1）----
say "② 预检闸（GPU1）"
cd "$R" || { say "✗ 进不去 $R"; exit 4; }
bash "$T/_preflight.sh" pretrain --tag M500L --data "$T/corpus-65k" --gpu 1 --need-gb 70 \
  --tokens 10000000000 2>&1 | tail -20 | sed 's/^/     /' | tee -a "$LOG"
PF=${PIPESTATUS[0]}
[ "$PF" = 0 ] || { say "❌ 预检没过 ⇒ 不起"; exit 5; }
say "   ✅ 预检通过"

#: ---- ③ 冒烟：legacy 腿的 seq 4096 ----
say "③ 冒烟：legacy @ seq 4096 跑 24 步"
rm -rf $T/_smoke4096L
CUDA_VISIBLE_DEVICES=1 timeout 900 $PY -u -m research.pretrain500 \
  --arch legacy --opt adamw --tag M500Lsmoke --seed 1337 \
  --data "$T/corpus-65k" --out-dir $T/_smoke4096L \
  --tokens 1600000 --seq 4096 --max-seq 4096 --seq-schedule "0.0:4096" \
  --batch 8 --grad-accum 4 --warmup 50 --min-ratio 0.1 --clip 1.0 \
  --eval-every 100000 --eval-batches 4 --log-every 5 --ckpt-every 100000 \
  > $T/_M500Lsmoke.log 2>&1
SMRC=$?
PEAK=$($PY - "$T/_smoke4096L/M500Lsmoke.jsonl" <<'PY'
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
OVER=$(awk -v p="$PEAK" -v c="$PEAK_CAP" 'BEGIN{print (p>c)?1:0}')
if [ "$SMRC" != 0 ] || [ "$OVER" = "1" ]; then
  say "   ⚠️ 4096 撑不住 ⇒ 退到 3072（0.85 处）"
  SEQSPEC="0.0:2048;0.85:3072"; MAXSEQ=3072
  tail -6 $T/_M500Lsmoke.log | sed 's/^/       /' | tee -a "$LOG"
else
  say "   ✅ 4096 可以（${PEAK}GB ≤ ${PEAK_CAP}GB）"
  SEQSPEC="0.0:2048;0.8:4096"; MAXSEQ=4096
fi
rm -rf $T/_smoke4096L

#: ---- ④ 起 M500L ----
say "④ 起 M500L（GPU1）· seq $SEQSPEC · max-seq $MAXSEQ"
cd "$R" || exit 6
CUDA_VISIBLE_DEVICES=1 setsid nohup $PY -u -m research.pretrain500 \
  --arch legacy --opt adamw --tag M500L --seed 1337 \
  --data "$T/corpus-65k" --out-dir "$OUT" --tokens "$TOK" \
  --curriculum "$CUR" \
  --seq 2048 --max-seq "$MAXSEQ" --seq-schedule "$SEQSPEC" \
  --batch 8 --grad-accum 4 --d 1280 --layers 26 --heads 16 --kv-heads 4 --mlp-ratio 2.7 \
  --warmup 500 --min-ratio 0.1 --clip 1.0 \
  --eval-every 1000 --eval-batches 0 --log-every 20 --ckpt-every 500 \
  > $T/_M500Lrun.log 2>&1 < /dev/null &

sleep 120
say "   进程数：$(pgrep -fc 'pretrain500 .*--tag M500L' || echo 0)"
say "   配方自报（关键字段）："
head -46 $T/_M500Lrun.log 2>/dev/null | grep -E '"(tag|arch|opt|params_total|layers|tie|seq|tokens_per_step|steps|tokens_planned|init|seed)"' | sed 's/^/     /' | tee -a "$LOG"
say "   最新一步：$(tail -1 $OUT/M500L.jsonl 2>/dev/null | cut -c1-200)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/     /' | tee -a "$LOG"
say "===== M500L 已起 · 盘 $(free_gb)G ====="
