#!/bin/bash
# After the V31/V32 training pipeline finishes: top-1 inference ablation on the
# V30 top-2-trained router (same weights, config num_experts_per_tok=1).
set -u
LOG=/root/_dl/v31_top1.log
exec >> "$LOG" 2>&1
echo "=== v31 top1 queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
while ! grep -q 'V31_PIPELINE_DONE' /root/_dl/pipeline_v31.log 2>/dev/null; do sleep 30; done
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
SRC=/root/autodl-tmp/moe_v30/router
DST=/root/autodl-tmp/moe_v30_top1/router
EV=/root/autodl-tmp/eval/moe_v30_top1
mkdir -p "$DST" "$EV"
cp "$SRC/config.json" "$DST/config.json"
for f in model.safetensors tokenizer.json tokenizer_config.json generation_config.json; do
  ln -sf "$SRC/$f" "$DST/$f"
done
"$PY" - <<'EOF'
import json
p = "/root/autodl-tmp/moe_v30_top1/router/config.json"
d = json.load(open(p, encoding="utf-8"))
d["num_experts_per_tok"] = 1
json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("top1 config num_experts_per_tok =", d["num_experts_per_tok"], flush=True)
EOF
echo "[$(date '+%H:%M:%S')] start top-1 evals"

"$PY" -u /root/_moe_board610_run.py --ckpt "$DST" --out "$EV/board610.jsonl" --bench-version v2
echo "[$(date '+%H:%M:%S')] top1 610 run rc=$?"
"$PY" -u /root/_moe_board610_score.py --answers "$EV/board610.jsonl" --name moe_v30_top1_v2 --repo . --bench-version v2 > "$EV/board610_score.json"
echo "[$(date '+%H:%M:%S')] top1 610 score rc=$?"

"$PY" -u /root/_moe_eval_arith_holdout.py --ckpt "$DST" --tok "$TOK" \
  --data /root/autodl-tmp/eval/arith_holdout_200.jsonl \
  --out "$EV/arith_holdout.json" --name moe_v30_top1 --ban 0
echo "[$(date '+%H:%M:%S')] top1 arith rc=$?"

"$PY" -u /root/_moe_eval_expert_suite.py --ckpt "$DST" --tok "$TOK" \
  --data docs/bench/agent_probes_v29.jsonl --out "$EV/agent_probes_v29.json" --name moe_v30_top1
echo "[$(date '+%H:%M:%S')] top1 agent probe rc=$?"

"$PY" -u /root/_moe_eval_expert_suite.py --ckpt "$DST" --tok "$TOK" \
  --data docs/bench/expert_suite_v23.jsonl --out "$EV/suite.json" --name moe_v30_top1
echo "[$(date '+%H:%M:%S')] top1 suite rc=$?"

echo "V31_TOP1_DONE $(date '+%F %T')"
