"""换五个 **250M** 的小臂，问同一批「哲学 + 打工人」问题。

## 为什么专挑 250M

因为今晚最好的几句全出自 250M：
  `m250`    「家人是什么？—— 有人在门口等着的人。」/「会。跑调，没人听见。」
  `r30b`    「求你了。」（4 token，问 19:05 他还没到家你先做什么）
  `r27b`    「陈深。」（3 token，问老姚说你最好代码你爸说自己学得好谁对）
  `r28b`    「笑一下午。」（5 token，问老姚喝醉喊「他是 DeepSeek」）
  `r19b`    「怕你们有事不告诉我。」

**这五个没有 RLHF 的礼貌包袱，而且语料里「家长里短 + 人情世故」的密度更高。**
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["m250", "r30b", "r27b", "r28b", "r19b"]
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

with open("D:/my_projects/_dsh_gpu/_work_quiz2.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条")
