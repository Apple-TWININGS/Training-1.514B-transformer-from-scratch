#!/bin/bash
# Retry V39 tool+code arm after fixing raw U+0085 in the tool_code mix.
# Same recipe: init V32, 1600 steps, lr 4e-7, pack1/batch1/seq4096.
set -u
LOG=/root/_dl/v39_tool_code_resume.log
exec >> "$LOG" 2>&1
echo "=== V39 tool_code resume start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
V39=$G/v39
EV=/root/autodl-tmp/eval/v39
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$EV" "$BOARD"
INIT=/root/autodl-tmp/experts_v23/reasoning_v32_agent_code.pt
MIX=$V39/v39_tool_code_mix.jsonl
CKPT=/root/autodl-tmp/experts_v23/reasoning_v39_tool_code.pt

"$PY" - "$MIX" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
raw = p.read_text(encoding="utf-8")
lines = raw.splitlines()
rows = [json.loads(x) for x in lines if x.strip()]
assert len(rows) == len(lines) == 33300, (len(rows), len(lines))
print("loader check OK rows", len(rows), flush=True)
PY
echo "[$(date '+%H:%M:%S')] loader check rc=$?"

echo "[$(date '+%H:%M:%S')] v39_tool_code train start (init V32 agent+code)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$MIX" \
  --out "$CKPT" --steps 1600 --pack 1 --batch 1 --seq 4096 --lr 4e-7 --warmup 100 \
  --log-every 100 --save-every 1600 --no-replacement --seed 1337 \
  > /root/_dl/train_v39_tool_code.log 2>&1
echo "[$(date '+%H:%M:%S')] v39_tool_code train rc=$?"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
    --out "$BOARD/v39_tool_code_610v3.jsonl" --bench-version v3
  echo "[$(date '+%H:%M:%S')] v39_tool_code 610v3 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py \
    --answers "$BOARD/v39_tool_code_610v3.jsonl" --name "v39_tool_code_v3" --repo . --bench-version v3 \
    > "$BOARD/v39_tool_code_610v3_score.json"
  echo "[$(date '+%H:%M:%S')] v39_tool_code 610v3 score rc=$?"
  "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/v39_tool_code_bfcl400.jsonl" \
    --ckpt "$CKPT" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
    --dtype bf16 --max-new 160 --variant plain
  echo "[$(date '+%H:%M:%S')] v39_tool_code bfcl400 rc=$?"
  "$PY" - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/eval/v39/v39_tool_code_bfcl400.jsonl')
if p.exists():
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    print('V39_TOOL_CODE_BFCL400', {'n': len(rows), 'ok': ok, 'rate': round(100*ok/max(1,len(rows)), 2)}, flush=True)
PY
else
  echo "[$(date '+%H:%M:%S')] v39_tool_code missing checkpoint"
fi
echo "V39_TOOL_CODE_RESUME_DONE $(date '+%F %T')"
