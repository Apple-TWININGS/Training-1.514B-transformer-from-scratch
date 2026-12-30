#!/bin/bash
# V45 top-1 inference ablation: same router weights, only set
# num_experts_per_tok=1 in a copied config (model weights are symlinked).
# Runs after V46 and before the old MLP-only V31b check.
set -u
LOG=/root/_dl/v45_top1.log
exec >> "$LOG" 2>&1
echo "=== V45 top-1 queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V46_SOUPANCHOR_DONE' /root/_dl/v46_soup_anchor.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== V46 done (or timeout); V45 top-1 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
SRC=/root/autodl-tmp/moe_v45_soup6/router
DST=/root/autodl-tmp/moe_v45_soup6/router_top1
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$DST" "$BOARD"
cp "$SRC/config.json" "$DST/config.json"
for f in model.safetensors tokenizer.json tokenizer_config.json generation_config.json; do
  ln -sf "$SRC/$f" "$DST/$f"
done
"$PY" - <<'EOF'
import json
p = "/root/autodl-tmp/moe_v45_soup6/router_top1/config.json"
d = json.load(open(p, encoding="utf-8"))
d["num_experts_per_tok"] = 1
json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("top1 config num_experts_per_tok =", d["num_experts_per_tok"], flush=True)
EOF
export EVAL_DTYPE=bf16
export MOE_TOP_K=1
"$PY" -u ops/eval/_moe_board_run.py --ckpt "$DST" \
  --out "$BOARD/v45_soup6_top1_610v3en.jsonl" --bench-version v3en
echo "[$(date '+%H:%M:%S')] V45 top-1 610v3en run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v45_soup6_top1_610v3en.jsonl" \
  --name v45_soup6_top1_v3en --repo . --bench-version v3en \
  > "$BOARD/v45_soup6_top1_610v3en_score.json"
echo "[$(date '+%H:%M:%S')] V45 top-1 610v3en score rc=$?"
echo "V45_TOP1_DONE $(date '+%F %T')"
