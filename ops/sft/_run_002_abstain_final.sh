#!/bin/bash
# 002: 最终 abstain 臂（base100p 起，grounding + abstain_block_v2 + replay，~2 token-epoch，lr1e-6）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
N=ground-abstain-b100-lr1e-6
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 停群聊 bot（让卡）"
bash /root/_kill_bots_002.sh >> /dev/null 2>&1 || true

echo "== 构建数据：grounding_sft_v2(3,518) + abstain_block_v2(2,691) + replay(1,500)"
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
RND.shuffle(chat)
replay=[]; seen=set()
for r in chat:
    k=(r["prompt"],r["answer"])
    if k in seen: continue
    seen.add(k); replay.append(r)
    if len(replay)>=1500: break
rows=ground+abst+replay
# 去重
seen=set(); out=[]
for r in rows:
    k=(r["prompt"],r["answer"])
    if k in seen: continue
    seen.add(k); out.append(r)
pathlib.Path("/root/autodl-tmp/ground_abstain_v1.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in out),encoding="utf-8")
print("rows:",len(out),"| grounding",len(ground),"abstain",len(abst),"replay",len(replay))
PY

echo "== 训练 560 步 · lr1e-6（≈2 token-epoch）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/ground_abstain_v1.jsonl --out "$C/sft_${N}.pt" --steps 560 \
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
bash /root/_supervise_bots.sh >> /root/_supervise.log 2>&1
touch /root/_abstain_final.done
echo "== [$(date '+%F %T')] 完成"
