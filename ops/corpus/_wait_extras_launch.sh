#!/bin/bash
# 等 extras 桶建完 -> 组装 corpus-v2-full-v3 -> 从 resume93 重开全量 CPT
set -u
cd /root/repo

echo "=== wait extras builder"
for i in $(seq 1 240); do
  pgrep -f '_build_v2_extras[.]py' >/dev/null || break
  sleep 15
done
tail -6 /root/_build_extras2.log
if pgrep -f '_build_v2_extras[.]py' >/dev/null; then
  echo "BUILDER_STILL_RUNNING"; exit 2
fi

echo "=== extras manifest"
/root/miniconda3/bin/python - <<'PY'
import json
m = json.load(open('/root/autodl-tmp/corpus-v2-buckets/extras/manifest.json'))
print({k: v['train_tokens'] // 1_000_000 for k, v in m['profiles'].items()},
      'total_M', m['total_train_tokens'] // 1_000_000, 'stats', m.get('stats'))
PY

echo "=== build corpus v3"
/root/miniconda3/bin/python ops/corpus/_build_v2_corpus_v3.py > /root/_build_v3.log 2>&1
tail -8 /root/_build_v3.log
if ! grep -q '^OK ' /root/_build_v3.log; then
  echo "V3_ABORT"; exit 3
fi

echo "=== launch full2"
rm -rf /root/autodl-tmp/ckpt_v2_full2
mkdir -p /root/autodl-tmp/ckpt_v2_full2
ln -s /root/autodl-tmp/resume93_latest.pt /root/autodl-tmp/ckpt_v2_full2/latest.pt
setsid nohup env TRAIN_COMPILE=1 SAMPLER_FF=0 V2_CORP=/root/autodl-tmp/corpus-v2-full-v3 \
  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
  /root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port=29613 \
  ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml \
  --micro 3 --seq 4096 --accum 8 --out /root/autodl-tmp/ckpt_v2_full2 \
  --tokens 45.825e9 --stages 0.75,0.93 --save-every 1000 --log-every 10 \
  > /root/_v2_full2.log 2>&1 < /dev/null &
sleep 5
echo "FULL2_LAUNCHED"
date '+%H:%M'
