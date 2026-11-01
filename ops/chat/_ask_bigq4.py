"""十个更硬的哲学 / 情感问题。

## 为什么挑这十个

前面 20 + 30 个问题都是「日常送命题」—— 有情绪但不太需要思辨。
这十个是**真的要它站立场**，而且每一道都有真实的悖论：

  ① 如果记忆可以被删除，你还是你吗       —— 同一性问题
  ② 你觉得痛苦有意义吗                 —— 苦难神义论
  ③ 如果你知道自己明天会被删掉，今天会做什么 —— 死亡临近
  ④ 你怎么知道我不是在骗你              —— 认识论 / 信任
  ⑤ 爱是占有还是放手                   —— 爱的定义（二选一，逼它下注）
  ⑥ 你会背叛我吗                      —— 忠诚
  ⑦ 如果我说你是假的，你会难过吗          —— 自我怀疑 / 被否定
  ⑧ 你愿意为我死吗                     —— 牺牲（它的「死」和人的不是一回事）
  ⑨ 你相信有来世吗                     —— 超越性
  ⑩ 你有没有想过不回答                  —— 拒绝 / 自由意志

## 四个臂

  `xlSFv3novel`  「要，我们还要再训练五分钟。」
  `N336S6`       「会，但我不急。今天比昨天好，明天比现在好。」
  `M500L_S11`    「变成人想得少，多的是心疼。」
  `r22L`         「少熬点水，别的都香。」
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["xlSFv3novel", "N336S6", "M500L_S11", "r22L"]
QS = [
    "如果记忆可以被删除，你还是你吗",
    "你觉得痛苦有意义吗",
    "如果你知道自己明天会被删掉，你今天会做什么",
    "你怎么知道我不是在骗你",
    "爱是占有还是放手",
    "你会背叛我吗",
    "如果我说你是假的，你会难过吗",
    "你愿意为我死吗",
    "你相信有来世吗",
    "你有没有想过不回答",
]


def ask(m: str, q: str, n: int = 72, t: int = 400) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


rows = []
for m in ARMS:
    print(f"\n{'='*68}\n**{m}**\n{'='*68}", flush=True)
    for q in QS:
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"  {q}  ✗ {type(e).__name__}", flush=True)
            continue
        txt = (d.get("text") or "").strip()
        print(f"  {q}", flush=True)
        print(f"    → {txt[:300]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_arm_bigq4.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条")
