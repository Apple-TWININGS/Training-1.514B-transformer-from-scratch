#!/bin/bash
# ============================================================================
#  等补语料跑完 → 用**最完整的语料**重启 M500（单条）
# ============================================================================
#  用户 2026-10-17：「500M 我不打算有下一轮 ⇒ 补好的语料这一轮必须吃进去；
#                    第二个臂停掉；用我们最完整的语料训练」
#
#  为什么需要重启：`Shards` 在启动时读 manifest 并 memmap 住分片，之后新增的
#  profile（tool/tool2/mathwp/ic2_tech/ic2_film…）对**已在跑的进程完全不可见**。
#  所以"用最完整语料"只有一个办法：等补语料收工，重新起一次。
#
#  三道闸（任何一道不过 ⇒ 不重启，保留现有那条继续跑）：
#    ① 课程表重建 rc=0 且所有路遍数 ≤ 上限
#    ② 语料总量比启动时**确实变多**（> 13.40B）且新路都在 manifest 里
#    ③ 预检通过 + 旧进程真的停了
#
#  记账：旧 run 的 jsonl / .pt 移到 `pretrain500/_superseded/`，不删也不覆盖。
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
R=$T/Training-a-transformer-from-scratch
OUT=$T/pretrain500
LOG=$T/_chain_restart.log
say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G'; }

say "===== 等补语料收工（最多 5 小时）====="
for i in $(seq 1 300); do
  n=$(pgrep -fc '^bash /root/autodl-tmp/_supplement_wave\.sh' 2>/dev/null); n=${n:-0}
  if [ "$n" = 0 ]; then say "  补语料已收工（第 $i 次检查）· 盘 $(free_gb)G"; break; fi
  [ $((i % 15)) = 0 ] && say "  还在补：$(tail -1 $T/_supplement5.log 2>/dev/null | cut -c1-90) · 盘 $(free_gb)G"
  sleep 60
done
sleep 20

#: ---- 闸① 重建课程表 ----
say "① 用当前 manifest 重建课程表"
$PY -u $T/_build_m500_curriculum.py 2>&1 | tail -32 | sed 's/^/   /' | tee -a "$LOG"
RC=${PIPESTATUS[0]}
if [ "$RC" != 0 ]; then say "❌ 课程表重建失败（rc=$RC）⇒ **不重启**，现有 M500 继续跑"; exit 3; fi

#: ---- 闸② 语料确实变多 + 新路都在 ----
say "② 核对语料是否真的变完整"
$PY - <<'PY' | tee -a "$LOG"
import json, pathlib, sys
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
P = {k: v["train_tokens"] for k, v in m["profiles"].items()}
tot = sum(P.values())
need = {"tool", "tool2", "mathwp", "math2", "ic2_code", "ic2_tech", "ic2_news", "law"}
missing = sorted(need - set(P))
print(f"   合计 {tot/1e9:.3f}B · {len(P)} 路 · 缺 {missing or '无'}")
for k in sorted(need & set(P)):
    print(f"     {k:10} {P[k]/1e6:8.1f}M")
ok = tot >= 13.40e9 and not missing
print(f"   {'✓ 通过' if ok else '✗ 不通过（总量或新路不全）'}")
raise SystemExit(0 if ok else 1)
PY
[ "$?" = 0 ] || { say "❌ 语料没变完整 ⇒ **不重启**"; exit 4; }
say "   ✅ 语料已完整"

#: ---- 记账：把旧 run 归档 ----
say "③ 归档旧的 M500 产物（不删不覆盖）"
mkdir -p $OUT/_superseded
STAMP=$(date +%m%d_%H%M)
for f in $OUT/M500.jsonl $OUT/M500.log $OUT/M500.latest.pt $OUT/M500.best.pt; do
  [ -f "$f" ] && mv -f "$f" "$OUT/_superseded/$(basename "${f%.*}").${STAMP}.${f##*.}" && say "   归档 $(basename "$f")"
done
ls -la $OUT/_superseded 2>/dev/null | tail -5 | sed 's/^/     /' | tee -a "$LOG"

#: ---- 停旧进程 ----
say "④ 停旧的 M500"
for p in $(pgrep -f 'pretrain500 .*--tag M500 --seed' || true); do kill "$p" && say "   killed $p"; done
sleep 10
LEFT=$(pgrep -fc 'pretrain500 .*--tag M500 --seed' 2>/dev/null); LEFT=${LEFT:-0}
if [ "$LEFT" != 0 ]; then for p in $(pgrep -f 'pretrain500 .*--tag M500 --seed'); do kill -9 "$p"; done; sleep 5; fi
say "   剩 $(pgrep -fc 'pretrain500 .*--tag M500 --seed' 2>/dev/null || echo 0) 条"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/     /' | tee -a "$LOG"

#: ---- 闸③ 预检 ----
say "⑤ 预检"
cd "$R" || { say "✗ 进不去 $R"; exit 5; }
bash "$T/_preflight.sh" pretrain --tag M500 --data "$T/corpus-65k" --gpu 0 --need-gb 70 \
  --tokens 10000000000 2>&1 | tail -10 | sed 's/^/     /' | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { say "❌ 预检没过 ⇒ 不起（旧 run 已停，需人工介入）"; exit 6; }

#: ---- 起 ----
say "⑥ 起重启后的 M500（完整语料 + 新课程表）"
CUR=$(cat $T/_m500_curriculum.txt)
rm -f $T/_M500run.log
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY -u -m research.pretrain500 \
  --arch modern --opt muon --tag M500 --seed 1337 \
  --data "$T/corpus-65k" --out-dir "$OUT" --tokens 10e9 \
  --curriculum "$CUR" \
  --seq 2048 --max-seq 4096 --seq-schedule "0.0:2048;0.8:4096" \
  --batch 8 --grad-accum 4 --d 1280 --layers 24 --heads 16 --kv-heads 4 --mlp-ratio 2.7 \
  --warmup 500 --min-ratio 0.1 --clip 1.0 \
  --eval-every 1000 --eval-batches 0 --log-every 20 --ckpt-every 500 \
  > $T/_M500run.log 2>&1 < /dev/null &
sleep 150
say "   进程数：$(pgrep -fc 'pretrain500 .*--tag M500 --seed' 2>/dev/null || echo 0)"
say "   语料（head 自报）：$(head -60 $T/_M500run.log | grep -o '"corpus_tokens": [0-9]*' | head -1)"
say "   最新一步：$(tail -1 $OUT/M500.jsonl 2>/dev/null | cut -c1-200)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/     /' | tee -a "$LOG"
say "===== 重启完成 · 盘 $(free_gb)G ====="
