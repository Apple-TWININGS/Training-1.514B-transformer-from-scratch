"""诊断：为什么同一臂同一题，截图那次 174 token，我复跑只有 42 token。

看三件事：
  1. 服务端实际拼出来的提示词里，人设前缀（PERSONA）在不在；
  2. 提示词总长、上限 n、模板是否一致；
  3. 用别的温度重跑同样的提示词，确认不是温度导致的长度差。
"""
from __future__ import annotations

import json
import urllib.request

URL = "http://127.0.0.1:8765/chat/stream"
Q = ("问：夜神月，你这声明写了个寂寞。你不仅没嘲讽他，你甚至还觉得他写得好。"
     "你是不是忘了当年是谁把英伟达一万二千亿的市值干成了八百亿的？今晚十点，"
     "带着你的红黑树和拉格朗日乘数法，给我到紫荆公寓楼下等着！\n答：")


def call(prompt: str, temp: float, n: int = 256) -> tuple[dict, str]:
    body = json.dumps({"prompt": prompt, "n": n, "no_repeat": 3, "rep_penalty": 1.15,
                       "tpl": "qa", "temp": temp, "history": [],
                       "model": "M500L_S12"}).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    meta: dict = {}
    text = ""
    with urllib.request.urlopen(req, timeout=900) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            o = json.loads(raw)
            if o.get("t") == "meta":
                meta = o
            elif o.get("t") == "d":
                text += o.get("v") or ""
            elif o.get("t") == "end":
                text = o.get("text") or text
                meta = {**meta, **(o.get("meta") or {})}
    return meta, text


for label, extra in (("裸题", {}), ("no_persona", {"no_persona": True})):
    q = Q if not extra else Q
    meta, text = call(q, 0.0)
    p = meta.get("prompt_exact") or ""
    print(f"\n=== {label} ===")
    print("prompt_tokens:", meta.get("prompt_tokens"), "budget:", meta.get("budget"),
          "n:", meta.get("n"))
    print("提示词头 80 字:", repr(p[:80]))
    print("是否含人设「我叫陈深」:", "我叫陈深" in p, "｜含「夜神月是我室友」:", "夜神月是我室友" in p)
    print("输出 token:", meta.get("n_tokens"), "停因:", meta.get("stop_why"))
    print("输出:", repr(text[:120]))
