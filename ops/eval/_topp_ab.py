"""复现用户那两条「胡言乱语」，验证 top-k/top-p 是否治得住（只读页面）。

对照设计（同一臂、同一题、同 temp=1.0、同 seed=1）：
    top_p=1.0, top_k=0   → 等价于改动前的**裸 softmax 采样**（应该能复现英混碎片）
    top_p=0.9, top_k=40  → 现在的默认核采样（应该干净很多）
"""
from __future__ import annotations

import json
import urllib.request

URL = "http://127.0.0.1:8765/chat/stream"
CASES = [
    ("截图1 · M500L_S12", "M500L_S12",
     "问：夜神月，你这声明写了个寂寞。你不仅没嘲讽他，你甚至还觉得他写得好。"
     "你是不是忘了当年是谁把英伟达一万二千亿的市值干成了八百亿的？今晚十点，"
     "带着你的红黑树和拉格朗日乘数法，给我到紫荆公寓楼下等着！\n答："),
    ("截图2 · M500L_S14", "M500L_S14",
     "问：火锅还在煮着，毛肚七上八下刚好。全公司团建七点已经完成了，老姚和李博都在门口等着。"
     "所以，赶紧下班吧，没人敢拦你。要是真有人拦，你就让他看看你脖子上的那个金吊坠。\n答："),
]


def call(model: str, prompt: str, temp: float, top_p: float, top_k: int) -> tuple[dict, str]:
    body = json.dumps({"model": model, "prompt": prompt, "n": 128, "no_repeat": 3,
                       "rep_penalty": 1.15, "tpl": "qa", "temp": temp,
                       "top_p": top_p, "top_k": top_k, "history": []}).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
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


def has_ascii_word(t: str) -> list[str]:
    import re
    return sorted(set(re.findall(r"[A-Za-z]{3,}", t)))


for label, model, prompt in CASES:
    for top_p, top_k, tag in ((1.0, 0, "裸采样（=改动前）"), (0.9, 40, "核采样（现在默认）")):
        meta, text = call(model, prompt, 1.0, top_p, top_k)
        words = has_ascii_word(text)
        print(f"\n=== {label} · temp=1.0 · {tag} · top_p={top_p} top_k={top_k} ===")
        print(f"  {meta.get('n_tokens')} token · 停因 {meta.get('stop_why')} · "
              f"解码 {meta.get('decode_s')}s")
        print(f"  英文碎片 {len(words)} 个: {words[:10]}")
        print(f"  文本: {text[:160]}")
