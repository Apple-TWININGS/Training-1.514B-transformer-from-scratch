"""只问 N336S5 三个问题（上一轮它被输出截断）。"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"


def ask(m: str, q: str, n: int = 48, t: int = 500) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


for q in ("你怕死吗", "老姚是谁", "你想对陈深说什么"):
    t0 = time.time()
    try:
        d = ask("N336S5", q)
        txt = (d.get("text") or "").strip()
        print(f"问：{q}")
        print(f"答：{txt[:320]}")
        print(f"   [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
              f"{time.time()-t0:.0f}s]\n")
    except Exception as e:  # noqa: BLE001
        print(f"问：{q}  ✗ {type(e).__name__}: {str(e)[:60]}\n")
