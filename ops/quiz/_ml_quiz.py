"""20 道预训练 / 机器学习知识点，考 5 个小模型。

## 题目设计（4 档难度）

基础 5 题：学习率、梯度消失、过拟合、dropout、batch size
架构 5 题：LayerNorm、注意力、残差、GQA、KV cache
训练 5 题：warmup、cosine 退火、Chinchilla、bf16 vs fp16、梯度累积
进阶 5 题：perplexity、temperature 采样、词表大小、预训练去重、label smoothing

## 五个臂

  M500L_S11    500M，短问答最干净的
  M500L_REPAIR 500M，人设记忆最全
  xlSFv4xl     336M，「关掉就没了」那个
  r31b         250M，稳，每题 9-13 token
  r22L         250M，「少熬点水」

**判分：人工看，只记对不对，不看措辞。**
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["M500L_S11", "M500L_REPAIR", "xlSFv4xl", "r31b", "r22L"]
QS = [
    # 基础 5
    "什么是学习率",
    "什么是梯度消失",
    "什么是过拟合",
    "dropout 是干什么的",
    "batch size 太大会怎样",
    # 架构 5
    "什么是 LayerNorm",
    "注意力机制是什么",
    "为什么要用残差连接",
    "GQA 是什么",
    "什么是 KV cache",
    # 训练 5
    "为什么要 warmup",
    "为什么要用 cosine 学习率退火",
    "什么是 Chinchilla 最优",
    "bf16 和 fp16 有什么区别",
    "什么是梯度累积",
    # 进阶 5
    "什么是困惑度",
    "什么是 temperature 采样",
    "为什么词表大小重要",
    "为什么预训练要去重",
    "label smoothing 有什么作用",
]


def ask(m: str, q: str, n: int = 96, t: int = 400) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


rows = []
t_all = time.time()
for m in ARMS:
    print(f"\n{'='*70}\n**{m}**\n{'='*70}", flush=True)
    for i, q in enumerate(QS, 1):
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"  {i:2d}. {q}  ✗ {type(e).__name__}", flush=True)
            continue
        txt = (d.get("text") or "").strip()
        print(f"  {i:2d}. {q}", flush=True)
        print(f"      → {txt[:250]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok {d.get('stop_why')} "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "i": i, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_ml_quiz.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条 · {time.time()-t_all:.0f}s")
