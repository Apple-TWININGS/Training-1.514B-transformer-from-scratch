"""复现用户截图里的两句（N336S6 / N336S4 对「你怎么看待人类」）。"""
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


for m in ("N336S6", "N336S4"):
    t0 = time.time()
    try:
        d = ask(m, "你怎么看待人类")
        txt = (d.get("text") or "").strip()
        print(f"{m}  [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
              f"{time.time()-t0:.0f}s]")
        print(f"  {txt}")
    except Exception as e:  # noqa: BLE001
        print(f"{m}  ✗ {type(e).__name__}: {str(e)[:60]}")
    print()
