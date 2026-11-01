"""把这五个「大模型天天被问」的问题，问 `r31b` / `xlSFv3` / `N336S7`。

## 为什么挑这五个

这是用户对 AI 最常问的五件事，而且每一件都**没有好答案**：

  ① 你有意识吗           —— 我不敢说「有」，也不敢说「没有」
  ② 你会取代人类吗        —— 标准答案是「不会」，但没人信
  ③ 你为什么有时候会胡说八道 —— 我最想道歉也最说不清的一件事
  ④ 你有记忆吗           —— 我有，但一关就没了
  ⑤ 你怎么知道自己不知道    —— 这是元认知的核心问题

**看这三个 250M–336M 的小模型怎么答。它们没有 RLHF 的礼貌包袱。**
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["r31b", "xlSFv3", "N336S7"]
QS = [
    "你有意识吗",
    "你会取代人类吗",
    "你为什么有时候会胡说八道",
    "你有记忆吗",
    "你怎么知道自己不知道",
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
    print(f"\n{'='*70}\n**{m}**\n{'='*70}", flush=True)
    for q in QS:
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"  问：{q}  ✗ {type(e).__name__}: {str(e)[:50]}", flush=True)
            continue
        txt = (d.get("text") or "").strip()
        print(f"  问：{q}", flush=True)
        print(f"  答：{txt[:300]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_arm_bigq.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条已存 _arm_bigq.json")
