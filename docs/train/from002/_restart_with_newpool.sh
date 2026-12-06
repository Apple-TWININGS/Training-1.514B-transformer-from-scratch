#!/bin/bash
# 一次性：验池子 → 改配比 → 改 BUCKETS → 重启 → 用 log.jsonl 的 profile 字段**证明**新池子在用
# 验收纪律：每一步都要打印"产物数字"，任何一项不达标就 exit，不重启。
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
MIXF=/root/repo/ops/train/_mix_v4_midzh.json
LOG=/root/_train_v1416_r15.log
OUT=/root/autodl-tmp/ckpt_31b_v2
POOL=/root/autodl-tmp/corpus-v21/dialog_zh3

echo "===== [1/7] 池子实测（数字节，不信 state.json）====="
$PY - <<'PY'
import pathlib, sys
d = pathlib.Path('/root/autodl-tmp/corpus-v21/dialog_zh3')
bins = sorted(d.glob('*.bin'))
if not bins:
    print("❌ 没有 bin，退出"); sys.exit(1)
tot = sum(f.stat().st_size for f in bins)
for f in bins:
    print(f"  {f.name:26s} {f.stat().st_size/2/1e6:8.2f}M token")
print(f"  合计 {tot/2/1e6:.2f}M token")
if tot / 2 < 100e6:
    print("❌ 池子 < 100M token，不重启"); sys.exit(1)
PY
[ $? -ne 0 ] && { echo "池子未达标准，终止"; exit 1; }

echo "===== [2/7] 篇切分自检（每篇片尾必须是 EOS）====="
$PY - <<'PY'
import pathlib, sys, numpy as np
sys.path.insert(0, '/root/repo')
from ops.corpus._masked_sampler import MaskedSampler
d = pathlib.Path('/root/autodl-tmp/corpus-v21/dialog_zh3')
bins = sorted(d.glob('*.bin'))
s = MaskedSampler({'dialog': 1.0}, {'dialog': ['dialog_zh3']}, seed=0)
ok = True
for b in bins:
    starts, lengths = s._index_of(b, 'dialog_zh3')
    data = np.memmap(b, dtype=np.uint16, mode='r')
    tails = [int(data[int(a)+int(n)-1]) for a, n in zip(starts[:200], lengths[:200])]
    good = sum(1 for t in tails if t == 1)
    print(f"  {b.name}: 篇数 {len(starts):,} · 抽 200 篇片尾是 EOS 的 {good}/200")
    if good < 190:
        ok = False
print("  " + ("✅ 篇切分正常" if ok else "❌ 篇切分异常"))
sys.exit(0 if ok else 1)
PY
[ $? -ne 0 ] && { echo "篇切分自检失败，终止"; exit 1; }

echo "===== [3/7] 改配比（按真实池子算遍数）====="
$PY - "$MIXF" <<'PY'
import json, sys, pathlib
p = sys.argv[1]
m = json.load(open(p, encoding='utf-8'))
m['mid']['dialog'] = 0.5
m['decay']['dialog'] = 1.5
json.dump(m, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print("  mid.dialog =", m['mid']['dialog'], "| decay.dialog =", m['decay']['dialog'])
# 遍数核算
pool = sum(f.stat().st_size for f in pathlib.Path('/root/autodl-tmp/corpus-v21/dialog_zh3').glob('*.bin')) / 2
MID_REM, DEC = 170288 - int(open('/root/autodl-tmp/ckpt_31b_v2/log.jsonl').read().strip().splitlines()[-1].split('"step": ')[1].split(',')[0]), 183105 - 170288
TPS = 196608
mw, dw = m['mid'], m['decay']
ms = mw['dialog'] / sum(mw.values())
ds = dw['dialog'] / sum(dw.values())
mt = MID_REM * TPS * ms
dt = DEC * TPS * ds
print(f"  mid 剩 {MID_REM:,} 步 → dialog 拿 {mt/1e6:.0f}M = {mt/pool:.2f} 遍")
print(f"  decay {DEC:,} 步 → dialog 拿 {dt/1e6:.0f}M = {dt/pool:.2f} 遍")
print(f"  合计 {(mt+dt)/pool:.2f} 遍（目标 1–3）")
PY

echo "===== [4/7] BUCKETS 指向新池 + 编译 ====="
grep -n '"dialog": \[' ops/train/_train_1b_v2.py
$PY -m py_compile ops/train/_train_1b_v2.py && echo "  编译 OK"

echo "===== [5/7] 停旧进程（PID 精确）====="
echo "  重启前: $(tail -1 $OUT/log.jsonl)"
PIDS=$(pgrep -f '[o]ps/train/_train_1b_v2.py' | tr '\n' ' ')
echo "  PIDs: $PIDS"
[ -n "$PIDS" ] && kill $PIDS 2>/dev/null
sleep 10
LEFT=$(pgrep -f '[o]ps/train/_train_1b_v2.py' | tr '\n' ' ')
[ -n "$LEFT" ] && { kill -9 $LEFT 2>/dev/null; sleep 3; }
echo "  剩余: $(pgrep -c -f '[o]ps/train/_train_1b_v2.py' || echo 0)"

echo "===== [6/7] 起新进程 ====="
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
echo "  launched pid=$!"

echo "===== [7/7] 180 秒后：配比 + 新池子是否真的在用 ====="
sleep 180
pgrep -af '[o]ps/train/_train_1b_v2.py' | wc -l
grep -E '进入 mid 阶段' "$LOG" | tail -1
echo "--- log.jsonl 里最近出现的 profile（出现 dialog_zh3 = 新池子在用）---"
tail -n 120 "$OUT/log.jsonl" | $PY -c "
import sys, json, collections
c = collections.Counter()
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    try: c[json.loads(line).get('profile')] += 1
    except Exception: pass
for k, v in c.most_common(12): print(f'   {str(k):16s} {v}')
"
tail -2 "$OUT/log.jsonl"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
