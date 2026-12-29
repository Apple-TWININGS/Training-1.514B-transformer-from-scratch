#!/bin/bash
# Post-V31 evaluation/attribution queue (single A800, sequential).
#   1. finish v38_soup_v28_replace IFEval-541 (resume; 406/541 were done)
#   2. BFCL-400 attribution: V21 codetool, V29, V32
#   3. WMT23 attribution: v28_replace and V33-DPO2
#   4. long-budget GSM (greedy 1024/2048, sample4 1024)
#   5. UltraData-SFT-2605 IF ablation (baseline external + control/arm)
#   6. DeepMind arithmetic + ASDiv for V27-2x, base, v28_replace
# Then updates the handoff/doc summary.  No other job may run on the GPU.
set -u
LOG=/root/_dl/post_v31_eval_queue.log
exec >> "$LOG" 2>&1
echo "=== post-V31 eval queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
EVF=/root/autodl-tmp/eval/external_full
ATTR=/root/autodl-tmp/eval/attribution
WMT=/root/autodl-tmp/eval/wmt23
V28=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt
mkdir -p "$EVF" "$ATTR" "$WMT"

echo "[$(date '+%H:%M:%S')] 1. v28 IFEval resume + score"
"$PY" -u ops/eval/_external_small_run.py --ckpt "$V28" --name v38_soup_v28_replace \
  --which ifeval --data-dir docs/bench/external_full --out-dir "$EVF" \
  --ifeval-file ifeval_541.jsonl --resume
echo "[$(date '+%H:%M:%S')] v28 ifeval resume rc=$?"
"$PY" -u ops/eval/_score_external_small.py --run-dir "$EVF" --name v38_soup_v28_replace \
  --data-dir docs/bench/external_full --ifeval-file ifeval_541.jsonl \
  --out "$EVF/v38_soup_v28_replace_external_summary.json"
echo "[$(date '+%H:%M:%S')] v28 ifeval score rc=$?"

echo "[$(date '+%H:%M:%S')] 2. BFCL-400 attribution"
for pair in "v21_codetool|/root/autodl-tmp/ckpt_sft_233000_v21_codetool.pt" \
            "v29_agent_code|/root/autodl-tmp/experts_v23/reasoning_v29_agent_code.pt" \
            "v32_agent_code|/root/autodl-tmp/experts_v23/reasoning_v32_agent_code.pt"; do
  name="${pair%%|*}"; ckpt="${pair#*|}"
  "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$ATTR/${name}_bfcl400.jsonl" \
    --ckpt "$ckpt" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data --dtype bf16 --max-new 160 --variant plain
  echo "[$(date '+%H:%M:%S')] $name bfcl400 rc=$?"
done
"$PY" - <<'PY'
import json, pathlib
base = pathlib.Path('/root/autodl-tmp/eval/attribution')
res = {}
for p in sorted(base.glob('*_bfcl400.jsonl')):
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    res[p.name[:-len('_bfcl400.jsonl')]] = {'n': len(rows), 'ok': ok, 'rate': round(ok / max(1, len(rows)) * 100, 2)}
(base / 'bfcl400_attribution_summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
print('BFCL_ATTRIBUTION', json.dumps(res, ensure_ascii=False), flush=True)
PY
echo "[$(date '+%H:%M:%S')] BFCL summary rc=$?"

echo "[$(date '+%H:%M:%S')] 3. WMT23 attribution"
"$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$V28" \
  --data-dir /root/autodl-tmp/quality_new_experts/mt_v33/src/wmt23 --out "$WMT/v28_replace.jsonl" --n 100 --max-new 160
echo "[$(date '+%H:%M:%S')] v28_replace WMT rc=$?"
"$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt /root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt \
  --data-dir /root/autodl-tmp/quality_new_experts/mt_v33/src/wmt23 --out "$WMT/v33_mt_dpo2.jsonl" --n 100 --max-new 160
echo "[$(date '+%H:%M:%S')] v33_mt_dpo2 WMT rc=$?"
HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
  --hyps "$WMT/v28_replace.jsonl" "$WMT/v33_mt_dpo2.jsonl" \
  --model-dir /root/autodl-tmp/models/comet --out /root/autodl-tmp/eval/wmt23_scores_postv31.json
echo "[$(date '+%H:%M:%S')] WMT COMET score rc=$?"

echo "[$(date '+%H:%M:%S')] 4. long-budget GSM"
bash ops/eval/_longbudget_gsm_queue.sh
echo "[$(date '+%H:%M:%S')] longbudget rc=$?"

echo "[$(date '+%H:%M:%S')] 5. UltraData IF ablation"
bash ops/eval/_ultradata_if_ablation_queue.sh
echo "[$(date '+%H:%M:%S')] ultradata rc=$?"

echo "[$(date '+%H:%M:%S')] 6. arithmetic external"
bash ops/eval/_arith_external_queue.sh
echo "[$(date '+%H:%M:%S')] arithmetic external rc=$?"

echo "POST_V31_EVAL_DONE $(date '+%F %T')"
