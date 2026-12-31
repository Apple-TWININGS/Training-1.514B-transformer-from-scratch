#!/bin/bash
set -u
cd /root/autodl-tmp/external_ifeval_bbh
# stop only any previous adaptive shard workers (exact script name; this script does not contain that string in argv)
for pid in $(pgrep -f 'gen_ifeval_adaptive.py' || true); do
  echo "stopping adaptive pid=$pid"
  kill "$pid" 2>/dev/null || true
done
sleep 2
for s in 0 1 2; do
  # fresh start for the three adaptive shards
  rm -f "results/ifeval_v16_s${s}.jsonl" "results/ifeval_v16_s${s}_summary.json"
  export NLTK_DATA=/root/nltk_data
  export PYTHONPATH=/root/autodl-tmp/external_ifeval_bbh
  setsid nohup /root/miniconda3/bin/python gen_ifeval_adaptive.py \
    --ckpt /root/autodl-tmp/ckpt_sft_233000_v16_cmmlu_official.pt \
    --input ifeval_input.jsonl \
    --output "results/ifeval_v16_s${s}.jsonl" \
    --summary "results/ifeval_v16_s${s}_summary.json" \
    --default-max-new 384 --cap-max-new 1280 --dtype bf16 \
    --shard-index "${s}" --shard-count 3 --progress-every 10 \
    > "logs/ifeval_v16_s${s}.log" 2>&1 < /dev/null &
  echo "SHARD_${s}_PID=$!"
done
sleep 3
ps -eo pid,etime,pcpu,args | grep gen_ifeval_adaptive | grep -v grep || true
