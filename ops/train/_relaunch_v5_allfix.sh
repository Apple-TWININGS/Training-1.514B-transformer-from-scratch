#!/bin/bash
# 2026-11-22 15:1x 一次性重启（用户授权）：把今天所有修复一次性带上
#   ① 采样器不再切掉片尾 EOS（lengths+1）—— 250M 用的是旧 Sampler，原样切窗口，所以会说人话；
#      1.5B 用 MaskedSampler 后把 EOS 删了，文档边界全丢（11-04 引入的回归）
#   ② EOS 注入改为父类方法，真正作用在 BlockSampler.next_tokens 上（长文兜底）
#   ③ 分片级样板词筛查真正生效（skypile 42% / md_gov 33% 样板词不再进）
#   ④ 配比：mid dialog 0.25 → 1.0（你说的 ×4）；decay dialog 1.5 → 3.0、novel 3.0 → 1.5
set -u
cd ${HOME}/repo || exit 1
PY=${HOME}/miniconda3/bin/python
MIXF=${HOME}/repo/ops/train/_mix_v4_midzh.json
LOG=${HOME}/_train_v1416_r15.log
OUT=${CKPT_DIR}/ckpt_31b_v2

echo "===== [1/6] 改配比前 ====="
$PY - "$MIXF" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print("mid.dialog =", m["mid"]["dialog"], "| decay.dialog =", m["decay"]["dialog"],
      "| decay.novel =", m["decay"]["novel"])
PY

echo "===== [2/6] 改配比 ====="
$PY - "$MIXF" <<'PY'
import json, sys
p = sys.argv[1]
m = json.load(open(p, encoding="utf-8"))
m["mid"]["dialog"] = 1.0        # 0.25 ×4
m["decay"]["dialog"] = 3.0      # 1.5 → 3.0
m["decay"]["novel"] = 1.5       # 3.0 → 1.5（小说腔挤掉口语）
m["_comment"] = (m.get("_comment", "") +
                 " ⭐2026-11-22 15:1x：mid dialog 0.25→1.0（×4）、decay dialog 1.5→3.0、decay novel 3.0→1.5。")
json.dump(m, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("新值 mid.dialog =", m["mid"]["dialog"], "| decay.dialog =", m["decay"]["dialog"],
      "| decay.novel =", m["decay"]["novel"])
PY
$PY -c "import json;json.load(open('$MIXF'));print('  JSON 校验 OK')" || { echo "❌ JSON 坏了，放弃重启"; exit 1; }

echo "===== [3/6] 确认代码修复在位 ====="
grep -n "lengths = ends - starts + 1" ops/corpus/_masked_sampler.py
grep -n "self._eos_fix(win)" ops/corpus/_block_sampler.py
grep -n "_shard_ok(b)" ops/corpus/_block_sampler.py
$PY -m py_compile ops/corpus/_masked_sampler.py ops/corpus/_block_sampler.py ops/train/_train_1b_v2.py && echo "  编译 OK"

echo "===== [4/6] 停旧进程（PID 精确）====="
echo "重启前 step: $(tail -1 $OUT/log.jsonl)"
echo "latest.pt: $(ls -l --time-style=+%F_%T $OUT/latest.pt | awk '{print $6}')"
PIDS=$(pgrep -f '[o]ps/train/_train_1b_v2.py' | tr '\n' ' ')
echo "  PIDs: $PIDS"
[ -n "$PIDS" ] && kill $PIDS 2>/dev/null
sleep 10
LEFT=$(pgrep -f '[o]ps/train/_train_1b_v2.py' | tr '\n' ' ')
echo "  剩余: ${LEFT:-无}"
[ -n "$LEFT" ] && { kill -9 $LEFT 2>/dev/null; sleep 3; }
echo "  最终剩余: $(pgrep -f '[o]ps/train/_train_1b_v2.py' | wc -l)"

echo "===== [5/6] 起新进程 ====="
MIX=$($PY - "$MIXF" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
m.pop("_comment", None)
print(json.dumps(m, ensure_ascii=False, separators=(",", ":")))
PY
)
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 SAMPLER_FF=1 TRAIN_COMPILE=1
nohup $PY -u ${HOME}/miniconda3/bin/torchrun \
  --nproc_per_node=2 --master_port=29860 ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --out "$OUT" --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$MIX" --save-every 500 --log-every 20 \
  >> "$LOG" 2>&1 &
echo "  launched pid=$!"

echo "===== [6/6] 90 秒后核对 ====="
sleep 90
echo "进程数: $(pgrep -f '[o]ps/train/_train_1b_v2.py' | wc -l)"
echo "--- 日志关键行 ---"
grep -E '进入 (base|mid|decay)|配比乘数|快进|不重放|mask\]|eos' "$LOG" | tail -8
echo "--- 报错? ---"
grep -cE 'Traceback|Error|RuntimeError' "$LOG" | tail -1
echo "--- 进度 ---"
tail -2 "$OUT/log.jsonl"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
