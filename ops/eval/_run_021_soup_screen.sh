#!/bin/bash
# 021：lr 臂跑完后，做模型融合快速筛选（纯规则 610，先不调 API）
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
C=${CKPT_DIR}/ckpt_021
EV=${CKPT_DIR}/eval/board
mkdir -p "$EV"
echo "== [$(date '+%F %T')] 等待 lr 臂完成"
for i in $(seq 1 600); do
  [ -f ${HOME}/_sft_clean-safe-mix-b100-lr5e-6.done ] && break
  sleep 60
done
# 顺手把 eq2 的 ckpt 改成特征名
[ -f "$C/sft_d5c_eq2.pt" ] && mv "$C/sft_d5c_eq2.pt" "$C/sft_clean-safe-eq-mix-b100-lr2.5e-6.pt"
EQ="$C/sft_clean-safe-eq-mix-b100-lr2.5e-6.pt"
CS="$C/sft_clean-safe-mix-b100-lr2.5e-6.pt"
DT="$C/sft_clean-domtool-mix-b100-lr2.5e-6.pt"

run_combo() {
  local name="$1"; shift
  local weights="$1"; shift
  local out="$C/sft_soup_${name}.pt"
  echo "== [$(date '+%F %T')] 融合 $name weights=$weights"
  $PY ops/eval/_soup_merge.py --ckpts "$@" --weights "$weights" --out "$out" > "${HOME}/_soup_${name}_merge.log" 2>&1
  echo "   merge rc=$?"
  CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$out" --out "$EV/sft_soup_${name}_610.jsonl" > "${HOME}/_soup_${name}_610.log" 2>&1
  echo "   610 rc=$? $(date '+%F %T')"
  touch "${HOME}/_soup_${name}.done"
}

run_combo cs-eq-5050 0.5,0.5 "$CS" "$EQ"
run_combo cs-eq-7030 0.7,0.3 "$CS" "$EQ"
run_combo cs-eq-3070 0.3,0.7 "$CS" "$EQ"
run_combo cs-dt-7030 0.7,0.3 "$CS" "$DT"
run_combo 3way-532   0.5,0.3,0.2 "$CS" "$EQ" "$DT"
touch ${HOME}/_soup_screen.done
echo "== [$(date '+%F %T')] 融合筛选全部完成"
