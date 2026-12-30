#!/bin/bash
# Generate 10 V44a stories (5 SFT titles + 5 new titles) after V44b, before V44c.
set -u
LOG=/root/_dl/v44a_stories10.log
exec >> "$LOG" 2>&1
echo "=== V44a stories10 queue start $(date '+%F %T') ==="
while ! grep -q 'V44B_DONE' /root/_dl/v44b.log 2>/dev/null; do sleep 30; done
echo "=== V44b done; V44a stories10 start $(date '+%F %T') ==="
cd /root/repo || exit 1
/root/miniconda3/bin/python -u ops/eval/_v44a_stories10.py \
  --ckpt /root/autodl-tmp/experts_v23/reasoning_v44_story.pt \
  --out /root/autodl-tmp/eval/story/v44a_10stories.jsonl --max-new 2000
echo "V44A_STORIES10_DONE $(date '+%F %T')"
