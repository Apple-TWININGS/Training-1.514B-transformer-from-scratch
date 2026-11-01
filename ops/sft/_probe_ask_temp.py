"""单条探针：看 worker 页面在 temp=0.9 下到底回了什么。"""
from __future__ import annotations

import json
import urllib.request

PAGE = "http://127.0.0.1:8765/ask"
BODY = {"model": "M500L_S12", "prompt": "12 + 7 等于多少？只回答数字。",
        "tpl": "qa", "n": 32, "temp": 0.9, "seed": 1}

req = urllib.request.Request(PAGE, data=json.dumps(BODY, ensure_ascii=False).encode(),
                             headers={"content-type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8")
    print("原始响应:", raw[:600])
    j = json.loads(raw)
    print("\n解析：")
    for k in ("ok", "model", "text", "n_tokens", "stop_why", "error"):
        if k in j:
            print(f"  {k} = {j[k]!r}")
except Exception as e:  # noqa: BLE001
    print("失败:", type(e).__name__, e)
