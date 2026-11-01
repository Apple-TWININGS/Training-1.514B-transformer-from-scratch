"""查证：截图里那段 174 token 的「夜神月」回复还能不能复现。

关键变量只有三个：
  1. 有没有人设前缀（`no_persona`）；
  2. 上限 `n`（当时页面是不是还压着 48）；
  3. 贪婪 or 采样（截图页脚写的是 `temp0`）。

`temp=0` 是贪婪解码，**只要提示词一致就逐字可复现** —— 这一点先验成立，
所以这里只跑 4 种组合，看哪一种能出 174 token 那个长度量级。
"""
from __future__ import annotations

import json
import urllib.request

URL = "http://127.0.0.1:8765/chat/stream"
Q = ("问：夜神月，你这声明写了个寂寞。你不仅没嘲讽他，你甚至还觉得他写得好。"
     "你是不是忘了当年是谁把英伟达一万二千亿的市值干成了八百亿的？今晚十点，"
     "带着你的红黑树和拉格朗日乘数法，给我到紫荆公寓楼下等着！\n答：")


def call(no_persona: bool, temp: float, n: int = 256) -> tuple[dict, str]:
    body = {"model": "M500L_S12", "prompt": Q, "n": n, "no_repeat": 3,
            "rep_penalty": 1.15, "tpl": "qa", "temp": temp,
            "top_p": 0.9, "top_k": 40, "history": []}
    if no_persona:
        body["no_persona"] = True
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    text, meta = "", {}
    with urllib.request.urlopen(req, timeout=900) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            o = json.loads(raw)
            if o.get("t") == "d":
                text += o.get("v") or ""
            elif o.get("t") == "end":
                text = o.get("text") or text
                meta = o.get("meta") or {}
    return meta, text


for no_persona in (True, False):
    for temp in (0.0, 0.8):
        meta, text = call(no_persona, temp)
        pt = (meta.get("prompt_exact") or "")
        print(f"\n== no_persona={no_persona} temp={temp} ==")
        print(f"   prompt_tokens={meta.get('prompt_tokens')} n={meta.get('n')} "
              f"输出 {meta.get('n_tokens')} token · 停因 {meta.get('stop_why')}")
        print(f"   人设前缀在提示词里: {'我叫陈深' in pt}")
        print(f"   输出: {text[:150]!r}")
