#!/bin/bash
# ============================================================================
#  去重臂的评测链 —— 「删掉重复省下的算力」这件事，**代价**在这条链上量
# ============================================================================
#  设计（每条都能对上一条断言）：
#
#   A. `xlv4dd × _recall_ruler`   ★ 关键读数
#      `_recall_ruler.jsonl` 按**重复次数**分组：
#        · `记忆·重复1（对照）` —— 去重前后**曝光完全一样**的题 ⇒ 两组分数**必须相同**
#          （不同就说明变的不止是重复，整个 A/B 作废）
#        · `记忆·重复5–19 / 20–99 / ≥100` —— 去重前被看 9k 遍，去重后 9 遍
#          ⇒ **掉多少 = 重复买到的东西值多少**
#      基准 `xlv4ctl` 已经量过：对照 31/40 · 5–19 是 23/40 · 20–99 是 39/40 · ≥100 是 8/11。
#
#   B. `xlv4dd × school_exam + _exam300` —— 能力有没有掉（不是记忆，是卷面）
#   C. `xlv4ctl / xlv4dd × _newfail_ruler`  —— 新料的**基线**（新批次还没教过的样子）
#   D. `xlv8 × 全部`  —— 新料教完的样子；与 C 的差就是新料的作用
#
#  评测一律走 GPU1：GPU0 上 v8 正在训练（占 ~33 GiB），
#  `wait_gpu 0 70000` 那种闸会把评测卡到 v8 结束 —— 没必要，GPU1 还有 46 GiB 空着。
set -u
T=/root/autodl-tmp
D=$T/sftnb
O=$T/evalxl
PY=/root/miniconda3-py311/bin/python
mkdir -p "$O"
export PYTHONUNBUFFERED=1
echo $$ > "$O/_dedupchain.pid"

echo "=========== 去重臂评测链 $(date -Iseconds) ==========="

#: v8 的排队脚本自己会等 xlv4dd，这里并行放出去 ⇒ GPU0 不空等
nohup setsid bash "$T/_launch_v8.sh" >> "$D/_v8_launch.log" 2>&1 &
echo "  已把 v8 排上（pid=$!，日志 $D/_v8_launch.log）"

wait_done() {   # $1=tag  → 0 完成 · 9 失败 · 8 超时
  local tag="$1" mk t=0
  mk=$(echo "$tag" | tr 'a-z' 'A-Z')
  while [ ! -f "$D/DONE_XL_$mk" ]; do
    if [ -f "$D/FAILED_XL_$mk" ]; then echo "  ✗ $tag 训练失败"; return 9; fi
    sleep 60; t=$((t+60))
    [ $((t % 900)) -le 60 ] && echo "  .. 等 $tag 第 $((t/60)) 分钟"
    [ "$t" -ge 21600 ] && { echo "  ✗ 等 $tag 超时"; return 8; }
  done
  return 0
}

ev() {  # $1=tag  $2=ruler  $3=gpu  $4=n
  local tag="$1" ruler="$2" gpu="$3" n="${4:-64}"
  local base out rc
  base=$(basename "$ruler" .jsonl)
  out="$O/$tag.$base.json"
  [ -f "$out" ] && { echo "  . $tag × $base 已有（$(( $(stat -c%s "$out") / 1024 )) KB）"; return 0; }
  [ -f "$D/sftXL-$tag.pt" ] || { echo "  X $tag 没权重，跳过"; return 1; }
  echo "  > $tag × $base（GPU$gpu n=$n）"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u "$T/_eval_school.py" \
      --stage "$tag=$D/sftXL-$tag.pt" --ruler "$T/$ruler" \
      --n "$n" --device cuda:0 --out "$out" > "$O/$tag.$base.log" 2>&1
  rc=$?
  echo "    rc=$rc 产物 $( [ -f "$out" ] && stat -c%s "$out" || echo 0 ) B"
  [ -f "$out" ] && grep -A9 '===== 汇总' "$O/$tag.$base.log" | tail -9 | sed 's/^/      /'
  return $rc
}

#: ---- A/B：等去重臂 ----
wait_done xlv4dd || exit 9

#: ⚠️ **尺子换过，缓存必须删**：`_recall_ruler.jsonl` 从 4 组×40 扩成 5 组（251 条，
#:    补了 ×3–4 的中间剂量点）。`ev` 是靠「产物文件在不在」跳过的 ——
#:    不删的话它会把**旧尺子的分数**当成新尺子的分数报出来，而且**不报错**。
#:    这是「两套判据各说各话」的同类事故，这里用一次显式删除挡掉。
for stale in "$O/xlv4ctl._recall_ruler.json" "$O/xlv4dd._recall_ruler.json"; do
  [ -f "$stale" ] && { echo "  删旧尺子的缓存：$(basename "$stale")"; rm -f "$stale"; }
done

echo
echo "[A] ★ xlv4dd × 记忆尺子（251 条 · 5 档剂量；对照组必须和 xlv4ctl 一样）"
ev xlv4dd _recall_ruler.jsonl 1 200
ev xlv4ctl _recall_ruler.jsonl 1 200
echo
echo "[B] 去重臂的卷面（能力有没有掉）"
ev xlv4dd school_exam.jsonl 1
ev xlv4dd _exam300.jsonl 1
echo
echo "[C] 新料的基线（新批次还没教过）"
ev xlv4ctl _newfail_ruler.jsonl 1
ev xlv4dd  _newfail_ruler.jsonl 1

#: ---- D：等 v8 ----
echo
echo "[D] 等 v8 训完"
wait_done xlv8 || exit 9
ev xlv8 _recall_ruler.jsonl 0 200
ev xlv8 _newfail_ruler.jsonl 0
ev xlv8 school_exam.jsonl 0
ev xlv8 _exam300.jsonl 0

echo
echo "=========== 完成 $(date -Iseconds) ==========="
ls -la "$O"/*.json 2>/dev/null | awk '{printf "  %-56s %9.1f KB\n", $9, $5/1024}'
touch "$D/DONE_DEDUPCHAIN"
