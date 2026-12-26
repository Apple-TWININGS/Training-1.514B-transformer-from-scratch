#!/bin/bash
# 002: 工具-安全修复臂（A 方案调整版）：init balance-tool，掺安全/工具/replay，单动 tool+safety
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
C=${CKPT_DIR}/ckpt_100p
E=${CKPT_DIR}/eval
N=tool-safety-repair-b100-lr1e-6
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 停 bot 让卡"
bash ${HOME}/_kill_bots_002.sh >> /dev/null 2>&1 || true

echo "== 构建数据（safety/tool/chat 等权）"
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
safety=rd("${CKPT_DIR}/ladder_safety_boost.jsonl")
tool=rd("${CKPT_DIR}/ladder_tool_cot_heavy.jsonl")
chat=rd("${CKPT_DIR}/ladder_chatfix_b100.jsonl")
RND.shuffle(safety); RND.shuffle(tool); RND.shuffle(chat)
n=1800
rows=safety[:n]+tool[:n]+chat[:n]
pathlib.Path("${CKPT_DIR}/tool_safety_repair.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows),encoding="utf-8")
print("rows",len(rows))
PY

echo "== 训练 700 步 lr1e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/sft_balance-tool-b100-lr2.5e-6.pt" \
  --sft ${CKPT_DIR}/tool_safety_repair.jsonl --out "$C/sft_${N}.pt" --steps 700 \
  --pack 1 --batch 8 --seq 1024 --log-every 25 --lr 1e-6 --warmup 20 > ${HOME}/_sft_${N}.log 2>&1
echo "  train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > ${HOME}/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
bash ${HOME}/_supervise_bots.sh >> ${HOME}/_supervise.log 2>&1
touch ${HOME}/_tool_repair.done
echo "== [$(date '+%F %T')] 完成"
