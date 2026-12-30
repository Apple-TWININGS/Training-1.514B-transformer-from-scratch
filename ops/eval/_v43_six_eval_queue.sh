#!/bin/bash
# V43 six-expert soup variants (after IF6 failed): V42six and Toolsix.
# Waits for the current chain (V42 probe -> GSM refs) to finish.
# V42six = 0.40 base + 0.10*[V31k, V31f, V32, V33-DPO2, V28, V42]
# Toolsix = 0.40 base + 0.10*[V31k, V31f, V32, V33-DPO2, V28, V41tool]
set -u
LOG=/root/_dl/v43_six_eval.log
exec >> "$LOG" 2>&1
echo "=== V43 six-soup eval waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v42_gsm_ref_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== ref queue gone; V43 six-soup eval start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v43_six
mkdir -p "$BOARD" "$EV"
export EVAL_DTYPE=bf16
V42SIX=/root/autodl-tmp/quality_new_experts/v43_v42six/v43_v42six.pt
TOOLSIX=/root/autodl-tmp/quality_new_experts/v43_toolsix/v43_toolsix.pt
[ -f "$V42SIX" ] || { echo "missing $V42SIX"; exit 1; }
[ -f "$TOOLSIX" ] || { echo "missing $TOOLSIX"; exit 1; }

for pair in "v43_v42six=$V42SIX" "v43_toolsix=$TOOLSIX"; do
  name=${pair%%=*}; ckpt=${pair#*=}
  echo "[$(date '+%H:%M:%S')] $name 610-v3en start"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" --out "$BOARD/${name}_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] $name 610-v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/${name}_610v3en.jsonl" \
    --name "${name}_v3en" --repo . --bench-version v3en > "$BOARD/${name}_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] $name 610-v3en score rc=$?"
done

echo "[$(date '+%H:%M:%S')] v43_v42six GSM100-320 start"
"$PY" -u ops/eval/_external_gsm_run.py --ckpt "$V42SIX" --name v43_v42six_gsm100 \
  --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --max-new 320 --resume
echo "[$(date '+%H:%M:%S')] v43_v42six GSM100 rc=$?"

echo "[$(date '+%H:%M:%S')] v43_toolsix BFCL-400 start"
"$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/v43_toolsix_bfcl400.jsonl" \
  --ckpt "$TOOLSIX" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
  --dtype bf16 --max-new 160 --variant plain
echo "[$(date '+%H:%M:%S')] v43_toolsix BFCL-400 rc=$?"
echo "V43_SIX_EVAL_DONE $(date '+%F %T')"
