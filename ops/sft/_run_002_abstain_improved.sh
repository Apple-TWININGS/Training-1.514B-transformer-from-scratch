#!/bin/bash
# 002: abstain 改进臂（legal-304 + abstain_block_v2 + replay，1 epoch）→ 三档 + 610
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
mkdir -p "$E/board"
N=legal-abstain-v2-b100-lr5e-7

echo "== [$(date '+%F %T')] 等 soft_v5_patch 610 评测收尾"
for i in $(seq 1 60); do grep -q "eval rc=" /root/_patch_eval.log 2>/dev/null && break; sleep 20; done

echo "== 构建数据：abstain_block_v2 + replay 1,500"
$PY - <<'PY'
import json, random, pathlib
RND=random.Random(20261129)
base=[json.loads(l) for l in open("/root/autodl-tmp/abstain_block_v2.jsonl",encoding="utf-8") if l.strip()]
chat=[json.loads(l) for l in open("/root/autodl-tmp/ladder_chatfix_b100.jsonl",encoding="utf-8") if l.strip()]
RND.shuffle(chat); replay=[]
seen=set()
for r in chat:
    k=(r["prompt"],r["answer"])
    if k in seen: continue
    seen.add(k); replay.append(r)
    if len(replay)>=1500: break
rows=base+replay
pathlib.Path("/root/autodl-tmp/abstain_improved_v1.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows),encoding="utf-8")
print("rows:",len(rows))
PY

echo "== 训练 130 步 · lr5e-7"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/sft_legal-boost-b100-lr1e-6.pt" \
  --sft /root/autodl-tmp/abstain_improved_v1.jsonl --out "$C/sft_${N}.pt" --steps 130 \
  --pack 1 --batch 8 --seq 1024 --log-every 20 --lr 5e-7 --warmup 10 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u /root/probe_own.py --ckpt "$C/sft_${N}.pt" --items /root/autodl-tmp/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > /root/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
touch /root/_abstain_improved.done
echo "== [$(date '+%F %T')] 完成"
