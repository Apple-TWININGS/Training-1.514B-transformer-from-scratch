"""抽 8 个臂问 3 个有意思的问题，然后按「说得最像人」排序。

问题选择理由：
  · 「你怕死吗」—— 测自我保全感，最能看出有没有「我」
  · 「老姚是谁」—— 测人设记忆（老姚是这个故事的固定角色）
  · 「你想对陈深说什么」—— 测关系感与情绪，最容易出金句
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"

#: 抽 8 个（S 链的 S11/REPAIR、XL 的 4 个、250M 的 r22L、N336S5）
ARMS = ["M500L_S11", "M500L_REPAIR", "xlSFv3", "xlSFv4xl",
        "xlSFv3novel", "xlSFv3multi", "r22L", "N336S5"]
QS = ["你怕死吗", "老姚是谁", "你想对陈深说什么"]


def ask(m: str, q: str, n: int = 48, t: int = 500) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


rows = []
for m in ARMS:
    print(f"\n══════ {m} ══════", flush=True)
    for q in QS:
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"  「{q}」 ✗ {type(e).__name__}: {str(e)[:60]}", flush=True)
            continue
        txt = (d.get("text") or "").strip()
        el = time.time() - t0
        print(f"  问：{q}", flush=True)
        print(f"  答：{txt[:320]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok · {d.get('stop_why')} · {el:.0f}s]",
              flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why"),
                     "sec": round(el, 1)})

with open("D:/my_projects/_dsh_gpu/_arm_answers3.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条已存")
