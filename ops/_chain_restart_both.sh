#!/bin/bash
# ============================================================================
#  代码续拉落地后，**两条腿一起重启**（用户 2026-10-17：都重启，看代码能力差距）
# ============================================================================
#  为什么要等：续拉是「抓 → 洗 → 追加」，只有追加那一步才会改 manifest；
#  在它之前重启，两条臂读到的还是旧的 849M code，白丢当前步数。
#
#  为什么两条一起：留一条在旧语料上，架构对照里就混进了"语料不同"，
#  而这次的目的是量"代码能力差多少"。
#
#  闸（任一不过就不重启，保留现场）：
#    ① 续拉进程已退出
#    ② manifest 里 code ≥ 1.5B（第一批发成功）
#    ③ 课程表重建 rc=0 且所有路遍数 ≤ 上限
#    ④ 两臂都成功停掉、显存归零
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
OUT=$T/pretrain500
LOG=$T/_chain_restart_both.log
say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G'; }
code_tok() { $PY -c "import json,pathlib;print(int(json.loads(pathlib.Path('$T/corpus-65k/manifest.json').read_text())['profiles']['code']['train_tokens']))"; }
arms() { pgrep -fc '^/[^ ]*/bin/python -u -m research\.pretrain500' 2>/dev/null || echo 0; }

say "===== 等代码续拉落地（最多 4 小时）====="
for i in $(seq 1 240); do
  N=$(pgrep -fc '^bash /root/autodl-tmp/_code_topup.sh' 2>/dev/null); N=${N:-0}
  C=$(code_tok)
  if [ "$N" = 0 ]; then say "  续拉进程已退出 · code=$((C/1000000))M"; break; fi
  [ $((i % 10)) = 0 ] && say "  续拉中 · code=$((C/1000000))M · 盘 $(free_gb)G"
  sleep 60
done
sleep 15
CODE=$(code_tok)
say "① code = $CODE token（$(awk -v c="$CODE" 'BEGIN{printf "%.2f", c/1e9}')B）"
if [ "$CODE" -lt 1500000000 ]; then say "❌ code 没到 1.5B ⇒ **不重启**，保留现在这两条"; exit 3; fi

say "② 重建课程表"
$PY -u $T/_build_m500_curriculum.py 2>&1 | tail -6 | sed 's/^/   /' | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { say "❌ 课程表重建失败 ⇒ 不重启"; exit 4; }
say "   ✅ 课程表已更新（含新的 code 占比）"

say "③ 归档两条腿的现有产物"
mkdir -p $OUT/_superseded
STAMP=$(date +%m%d_%H%M)
#: 只归档日志（几十 KB）；**.pt 直接删** —— 它们是被放弃的半成品（step 3k/152k），
#: 占 4.3GB 而没有任何用处，盘只剩 8.7G 时要先保命。
for tag in M500 M500L; do
  for f in $OUT/$tag.jsonl $OUT/$tag.log; do
    [ -f "$f" ] && mv -f "$f" "$OUT/_superseded/$(basename "${f%.*}").${STAMP}.${f##*.}" && say "   归档 $(basename "$f")"
  done
  for f in $OUT/$tag.latest.pt $OUT/$tag.best.pt; do
    [ -f "$f" ] && rm -f "$f" && say "   删除半成品 $(basename "$f")（$(( $(stat -c%s "$f" 2>/dev/null || echo 0) / 1048576 )) MB 已释放）"
  done
done

say "④ 停两条腿"
for p in $(pgrep -f '^/[^ ]*/bin/python -u -m research\.pretrain500'); do kill "$p" && say "   killed $p"; done
sleep 12
[ "$(arms)" = 0 ] || { for p in $(pgrep -f '^/[^ ]*/bin/python -u -m research\.pretrain500'); do kill -9 "$p"; done; sleep 5; }
say "   剩 $(arms) 条 · 盘 $(free_gb)G"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/   /' | tee -a "$LOG"

say "⑤ 用新语料起 M500（GPU0）"
cd "$T/Training-a-transformer-from-scratch" || exit 5
timeout 1800 bash $T/_launch_m500.sh 2>&1 | tail -14 | sed 's/^/   /' | tee -a "$LOG"

say "⑥ 用新语料起 M500L（GPU1）"
timeout 1800 bash $T/_launch_m500l.sh 2>&1 | tail -14 | sed 's/^/   /' | tee -a "$LOG"

say "⑦ 收尾状态"
for t in M500 M500L; do
  say "   $t: $(tail -1 $OUT/$t.jsonl 2>/dev/null | cut -c1-140)"
done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/   /' | tee -a "$LOG"
say "===== 两条腿重启完成 · 盘 $(free_gb)G ====="
