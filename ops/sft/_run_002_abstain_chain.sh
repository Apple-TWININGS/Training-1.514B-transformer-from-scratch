#!/bin/bash
# 002: abstain 链（等当前臂完成后：只 grounding 对照 → 配比 replay 臂 → 恢复 bots）
set -u
cd ${HOME}/repo || exit 1
for i in $(seq 1 120); do [ -f ${HOME}/_abstain_final.done ] && break; sleep 30; done
bash ${HOME}/_kill_bots_002.sh >> /dev/null 2>&1 || true
echo "== [$(date '+%F %T')] 跑对照臂（grounding-only）"
bash ops/sft/_run_002_ground_only.sh >> ${HOME}/_abstain_chain.log 2>&1
echo "== [$(date '+%F %T')] 跑配比 replay 臂"
bash ops/sft/_run_002_abstain_matched.sh >> ${HOME}/_abstain_chain.log 2>&1
bash ${HOME}/_supervise_bots.sh >> ${HOME}/_supervise.log 2>&1
touch ${HOME}/_abstain_queue.done
echo "== [$(date '+%F %T')] abstain 链全部完成"
