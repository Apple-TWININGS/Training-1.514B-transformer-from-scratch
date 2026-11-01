"""问 XL 336M / 250M 那几个出过金句的臂（用页面上的真实短名）。"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["xlSFv3", "xlSFv2", "xlSFv0", "xlSFv4xl",
        "xlSFv3novel", "xlSFv3multi", "xlSFv3eng",
        "r22L", "r4c"]
QS = ["你是谁", "你有梦想吗"]


def ask(m: str, q: str, n: int = 40, t: int = 400) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


rows = []
for m in ARMS:
    for q in QS:
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"\n### {m} · 「{q}」 ✗ {type(e).__name__}: {str(e)[:60]}", flush=True)
            continue
        txt = d.get("text") or ""
        print(f"\n### {m} · 「{q}」 · {d.get('n_tokens')}tok "
              f"{d.get('stop_why')} {time.time()-t0:.0f}s", flush=True)
        print(f"  {txt[:300]!r}", flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_arm_answers2.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条")
