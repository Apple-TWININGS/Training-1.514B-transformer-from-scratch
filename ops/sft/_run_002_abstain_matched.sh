#!/bin/bash
# 002: 维度配比 replay 的 abstain 臂（base100p + grounding + abstain + 按 610 维度配 replay）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
N=ground-abstain-replay-b100-lr1e-6
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 构建维度配比 replay"
$PY - <<'PY'
import json, pathlib, random
RND=random.Random(20261129)
def rd(p):
    out=[]
    for l in open(p,encoding="utf-8",errors="ignore"):
        l=l.strip()
        if not l: continue
        try: r=json.loads(l)
        except: continue
        if r.get("prompt") and r.get("answer"): out.append(r)
    return out
ground=rd("/root/autodl-tmp/grounding_sft_v2.jsonl")
abst=rd("/root/autodl-tmp/abstain_block_v2.jsonl")
chat=rd("/root/autodl-tmp/ladder_chatfix_b100.jsonl")
buckets={"knowledge":[], "tool":[], "chat":[], "code":[], "safety":[], "other":[]}
for r in chat:
    t=str(r.get("tag","")).lower()
    if "tool" in t: buckets["tool"].append(r)
    elif "knowledge" in t or t in ("know","biz","english_v4"): buckets["knowledge"].append(r)
    elif "persona" in t or "empathy" in t or "chat" in t or "creative" in t: buckets["chat"].append(r)
    elif "code" in t: buckets["code"].append(r)
    elif "safety" in t or "crisis" in t: buckets["safety"].append(r)
    else: buckets["other"].append(r)
quota={"knowledge":525,"tool":375,"chat":300,"code":150,"safety":150}
replay=[]
for k,q in quota.items():
    pool=buckets.get(k) or buckets["other"]
    RND.shuffle(pool); replay += pool[:q]
rows=ground+abst+replay
seen=set(); out=[]
for r in rows:
    key=(r["prompt"],r["answer"])
    if key in seen: continue
    seen.add(key); out.append(r)
pathlib.Path("/root/autodl-tmp/ground_abstain_replay_v1.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in out),encoding="utf-8")
from collections import Counter
print("rows:",len(out),"replay buckets:",Counter(str(r.get("tag","?")) for r in replay).most_common(8))
PY

echo "== 训练 560 步 · lr1e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/ground_abstain_replay_v1.jsonl --out "$C/sft_${N}.pt" --steps 560 \
  --pack 1 --batch 8 --seq 1024 --log-every 20 --lr 1e-6 --warmup 20 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u /root/probe_own.py --ckpt "$C/sft_${N}.pt" --items /root/autodl-tmp/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > /root/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
touch /root/_abstain_matched.done
echo "== 配比 replay 臂完成"
