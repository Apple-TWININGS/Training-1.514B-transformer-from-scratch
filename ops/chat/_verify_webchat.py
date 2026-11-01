"""验 webchat（8765）端到端能用：页面能取、几个臂能答。"""
from __future__ import annotations

import json
import urllib.request

BASE = "http://127.0.0.1:8765"

try:
    with urllib.request.urlopen(f"{BASE}/", timeout=60) as r:
        html = r.read().decode("utf-8", errors="replace")
    print(f"① 页面 HTML: {len(html):,} 字节  ✅")
except Exception as e:  # noqa: BLE001
    print(f"① 页面 ✗ {type(e).__name__}: {e}")
    raise SystemExit(1)

try:
    d = json.loads(urllib.request.urlopen(f"{BASE}/bench/items", timeout=60).read().decode())
    arms = d.get("arms") or []
    print(f"② /bench/items: {len(arms)} 个臂  ✅")
except Exception as e:  # noqa: BLE001
    print(f"② /bench/items ✗ {type(e).__name__}: {e}")

print("③ 实问三个臂：")
for m in ("xlSFv4xl", "r22L", "N336S6"):
    body = json.dumps({"prompt": "问：你是谁\n答：", "model": m, "n": 24,
                       "native": False, "no_repeat": 0,
                       "rep_penalty": 1.0}).encode()
    req = urllib.request.Request(f"{BASE}/ask", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as x:
            d = json.loads(x.read().decode())
        txt = (d.get("text") or "").strip()
        print(f"   {m:10s} {d.get('n_tokens')}tok {d.get('stop_why')} "
              f"→ {txt[:46]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"   {m:10s} ✗ {type(e).__name__}: {str(e)[:50]}")
