#!/bin/bash
# 021：人设/口语 smoke 臂（2026-11-27 晚）
# 底座 = clean-safe-mix（293）；数据 = 1500 生成人设(960 通过) + 金句口吻 + 老姚对白
# 目的：验证“小数据低 lr 能否撬动人味”，跑完先看直聊 13 题，再看 610 有没有掉。
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_021
E=/root/autodl-tmp/eval
NAME=persona-smoke-b100-lr1e-6
BASE=$C/sft_clean-safe-mix-b100-lr2.5e-6.pt
MIXED=/root/autodl-tmp/sft/persona_mixed_20261127.jsonl
mkdir -p "$E" /root/autodl-tmp/sft

# 合并数据（一次生成，后续可复用）
$PY - <<'PY'
import json, pathlib
rows=[]
for f in ["/root/autodl-tmp/sft/persona_train_20261127.jsonl",
          "/root/autodl-tmp/sft/persona_gold_20261127.jsonl",
          "/root/autodl-tmp/sft/roleplay_laoyao_20261127.jsonl"]:
    p=pathlib.Path(f)
    if not p.exists(): continue
    for line in p.open(encoding="utf-8", errors="ignore"):
        try: r=json.loads(line)
        except: continue
        q=str(r.get("prompt") or "").strip(); a=str(r.get("answer") or "").strip()
        if q and a: rows.append({"prompt":q,"answer":a,"tag":str(r.get("tag") or "persona")})
seen=set(); uniq=[]
for r in rows:
    k=r["prompt"]+"\x00"+r["answer"]
    if k in seen: continue
    seen.add(k); uniq.append(r)
pathlib.Path("/root/autodl-tmp/sft/persona_mixed_20261127.jsonl").write_text(
    "\n".join(json.dumps(r,ensure_ascii=False) for r in uniq), encoding="utf-8")
print("persona mixed rows:", len(uniq))
PY

echo "== [$(date '+%F %T')] 等待模型融合快筛完成"
for i in $(seq 1 600); do
  [ -f /root/_soup_screen.done ] && break
  sleep 60
done
echo "== [$(date '+%F %T')] 开始人设 smoke 臂（5 epochs lr 1e-6）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$MIXED" \
  --out "$C/sft_persona-smoke-b100-lr1e-6.pt" --steps 180 --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 30 --lr 1e-6 --warmup 20 > /root/_sft_persona_smoke.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_chat_qual.py --ckpt "$C/sft_persona-smoke-b100-lr1e-6.pt" \
  --out "$E/chat_qual_persona_smoke.json" > /root/_eval_persona_smoke_qual.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_persona-smoke-b100-lr1e-6.pt" \
  --out "$E/board/sft_persona_smoke_610.jsonl" > /root/_eval_persona_smoke_610.log 2>&1
touch /root/_persona_smoke.done
echo "== [$(date '+%F %T')] 人设 smoke 全部完成"
