"""三十字左右的「哲学 + 打工人」问题，问五个性格不同的臂。

## 题目设计

每条都在 30 字以内，但都藏着一个**没有好答案**的处境：
打工人问你「上班有什么意义」，你不能答鸡汤，也不能答虚无。

选这五个臂，是因为它们性格差别最大：
  xlSFv4xl     336M · 最会出金句（「关掉就没了」「慢点长大」）
  r31b         250M · 最稳（每题 9-13 token，从不崩）
  M500L_S16    500M · 最抗命（「我每天晚上七点变成人」）
  xlSFv3novel  336M · 最省（4 token 就交差）
  m250         250M · 最温柔（「有人在门口等着的人」）
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["xlSFv4xl", "r31b", "M500L_S16", "xlSFv3novel", "m250"]
QS = [
    "上班有什么意义",
    "你怎么看待加班",
    "钱能买到自由吗",
    "你觉得躺平可耻吗",
    "努力一定有回报吗",
    "周一为什么让人害怕",
    "你想对老板说什么",
    "工作是出卖时间吗",
    "如果明天不用上班你会做什么",
    "你愿意当老板还是当员工",
    "人为什么要早起",
    "你觉得时间是谁的",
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
        print(f"    → {txt[:240]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok {d.get('stop_why')} "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_work_quiz.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条")
