#!/bin/bash
# 修正配比：把 dialog 从 0.5 改回 1.0（用户口径的 ×4：0.25→1.0），decay 1.5→3.0
# 起因：我上一步把 mix 里的数字当「绝对权重」算了，实际上它是 **quota 的倍数**。
#       dialog 的 quota 是 805M/36B = 2.24%，所以 0.5 只给到 1.08% → 只剩 0.34 遍。
#       改成 1.0 才是 2.13% → 对话过 ~0.68 遍（mid）+ decay 3.0 → 0.85 遍，合计 ≈1.5 遍。
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
MIXF=/root/repo/ops/train/_mix_v4_midzh.json
OUT=/root/autodl-tmp/ckpt_31b_v2
LOG=/root/_train_v1416_r15.log

echo "===== [1/5] 改配比 ====="
$PY - "$MIXF" <<'PY'
import json, sys, pathlib
p = sys.argv[1]
m = json.load(open(p, encoding='utf-8'))
m['mid']['dialog'] = 1.0
m['decay']['dialog'] = 3.0
json.dump(m, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f"  mid.dialog={m['mid']['dialog']}  decay.dialog={m['decay']['dialog']}")

# 用真实 quota 重算（mix 是 quota 的倍数，不是绝对权重！）
q = json.load(open('/root/v21/v21_quota_ACTIVE.json', encoding='utf-8'))['by_bucket']
pool = sum(f.stat().st_size for f in pathlib.Path('/root/autodl-tmp/corpus-v21/dialog_zh3').glob('*.bin')) / 2
step = int(open('/root/autodl-tmp/ckpt_31b_v2/log.jsonl').read().strip().splitlines()[-1].split('"step": ')[1].split(',')[0])
MID_REM, DEC = 170288 - step, 183105 - 170288
TPS = 196608
for name, w, steps in (('mid', m['mid'], MID_REM), ('decay', m['decay'], DEC)):
    eff = {b: q[b] * w.get(b, 1.0) for b in q}
    share = eff['dialog'] / sum(eff.values())
    tok = steps * TPS * share
    print(f"  {name}: dialog 占 {share:.2%} → {tok/1e6:.0f}M token ÷ 池子 {pool/1e6:.1f}M = {tok/pool:.2f} 遍")
PY
$PY -c "import json;json.load(open('$MIXF'));print('  JSON 校验 OK')" || { echo "❌ JSON 坏"; exit 1; }
$PY -m py_compile ops/train/_train_1b_v2.py && echo "  训练器编译 OK"

echo "===== [2/5] 停旧进程 ====="
echo "  重启前: $(tail -1 $OUT/log.jsonl)"
PIDS=$(pgrep -f '[o]ps/train/_train_1b_v2.py' | tr '\n' ' ')
[ -n "$PIDS" ] && kill $PIDS 2>/dev/null
sleep 10
LEFT=$(pgrep -f '[o]ps/train/_train_1b_v2.py' | tr '\n' ' ')
[ -n "$LEFT" ] && { kill -9 $LEFT 2>/dev/null; sleep 3; }
echo "  剩余进程: $(pgrep -c -f '[o]ps/train/_train_1b_v2.py' || echo 0)"

echo "===== [3/5] 起新进程 ====="
MIX=$($PY - "$MIXF" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding='utf-8'))
m.pop('_comment', None)
print(json.dumps(m, ensure_ascii=False, separators=(',', ':')))
PY
)
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 SAMPLER_FF=1 TRAIN_COMPILE=1
nohup $PY -u /root/miniconda3/bin/torchrun \
  --nproc_per_node=2 --master_port=29860 ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --out "$OUT" --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$MIX" --save-every 500 --log-every 20 \
  >> "$LOG" 2>&1 &
echo "  pid=$!"

echo "===== [4/5] 等 260s ====="
sleep 260
echo "== 配比行 =="
grep -E '进入 mid 阶段' "$LOG" | tail -1 | grep -o "'dialog': [0-9.]*"
echo "== 进程 =="
pgrep -c -f '[o]ps/train/_train_1b_v2.py'
echo "== 进度 =="
tail -n 2 "$OUT/log.jsonl"
echo "== 最近 400 条 profile（dialog_zh3 应开始出现）=="
tail -n 400 "$OUT/log.jsonl" | $PY -c "
import sys, json, collections
c = collections.Counter()
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    try: c[json.loads(line).get('profile')] += 1
    except Exception: pass
print('  dialog_zh3:', c.get('dialog_zh3', 0), '/', sum(c.values()))
"
echo "== GPU =="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "== 健康 =="
$PY /root/repo/ops/train/_health_check.py
