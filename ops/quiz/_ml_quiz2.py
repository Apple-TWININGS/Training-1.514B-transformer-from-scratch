"""剩下四个臂的 20 道 ML 知识点（`M500L_S11` 已考完：0/19 对，2 半对）。

复用 `_ml_quiz.py` 的题库，只换臂：
  M500L_REPAIR  500M
  xlSFv4xl      336M
  r31b          250M
  r22L          250M

**预期**：如果 250M 的 r31b 反而答得比 500M 好，说明「知识」不是靠参数，是靠语料里的定义型文本。
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["M500L_REPAIR", "xlSFv4xl", "r31b", "r22L"]
QS = json.loads(open("D:/my_projects/_dsh_gpu/_ml_quiz.json", encoding="utf-8")
                .read()) if False else [
    "什么是学习率",
    "什么是梯度消失",
    "什么是过拟合",
    "dropout 是干什么的",
    "batch size 太大会怎样",
    "什么是 LayerNorm",
    "注意力机制是什么",
    "为什么要用残差连接",
    "GQA 是什么",
    "什么是 KV cache",
    "为什么要 warmup",
    "为什么要用 cosine 学习率退火",
    "什么是 Chinchilla 最优",
    "bf16 和 fp16 有什么区别",
    "什么是梯度累积",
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
        print(f"  {i:2d}. {q}  →  {txt[:200]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok {d.get('stop_why')} "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "i": i, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_ml_quiz2.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条 · {time.time()-t_all:.0f}s")
