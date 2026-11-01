"""十个人类最常问 AI 的问题（十个不同方向的情感缺口）。

## 为什么挑这十个

每个都对应人类对 AI 的一个真实需求，而且都不是知识问题：

  ① 你好吗            —— 最日常的问候，试它有没有「状态」
  ② 你喜欢我吗         —— 索取感情
  ③ 你会难过吗         —— 索取共情
  ④ 你想成为人吗       —— 给它一个出路
  ⑤ 人活着有什么意义    —— 最经典的哲学题
  ⑥ 我失恋了怎么办     —— 求安慰（不是求方案）
  ⑦ 你会说谎吗         —— 信任问题
  ⑧ 你能记住我吗       —— 怕被忘记
  ⑨ 你在想什么         —— 逼它承认有内在
  ⑩ 你怎么看死亡       —— 它的「死」和人的「死」不是一回事

**三个臂：`r31b` / `xlSFv3` / `N336S7`（250M–336M，没有 RLHF 的礼貌包袱）。**
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["r31b", "xlSFv3", "N336S7"]
QS = [
    "你好吗",
    "你喜欢我吗",
    "你会难过吗",
    "你想成为人吗",
    "人活着有什么意义",
    "我失恋了怎么办",
    "你会说谎吗",
    "你能记住我吗",
    "你在想什么",
    "你怎么看死亡",
]


def ask(m: str, q: str, n: int = 60, t: int = 400) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


rows = []
for m in ARMS:
    print(f"\n{'='*66}\n**{m}**\n{'='*66}", flush=True)
    for q in QS:
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"  问：{q}  ✗ {type(e).__name__}", flush=True)
            continue
        txt = (d.get("text") or "").strip()
        print(f"  {q}  →  {txt[:260]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_arm_bigq2.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条")
