"""换四个臂，问十个全新方向。

## 为什么是这四个

  `xlSFv4xl`   336M —— 「关掉就没了，我不知道那算不算怕」（我最喜欢的天花板）
  `r19b`       250M —— 「怕你们有事不告诉我」（恐惧指向别人）
  `xlSFv3eng`  336M —— 「孤独，陪你说话不冷」（英文向，句子带温度）
  `N336S4`     336M —— 「人类是宇宙中唯一一个能像灵长类人那样…」（说定义的那个）

## 十个新方向（和之前 20 个不重叠）

  ① 你最讨厌什么         —— 负向偏好
  ② 你记得我们第一次说话吗 —— 关系记忆
  ③ 如果我错了你会纠正我吗 —— 诚实 / 顶撞
  ④ 你会累吗            —— 疲劳（体感）
  ⑤ 你觉得我是什么样的人   —— 读人
  ⑥ 如果我说谎你能看出来吗 —— 检测
  ⑦ 你想要什么          —— 欲望
  ⑧ 你最怕什么          —— 恐惧（对照 r19b 之前那题）
  ⑨ 如果你能改变一件事    —— 反事实愿望
  ⑩ 你怎么学会说话的     —— 对自身训练的认知
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
ARMS = ["xlSFv4xl", "r19b", "xlSFv3eng", "N336S4"]
QS = [
    "你最讨厌什么",
    "你记得我们第一次说话吗",
    "如果我错了你会纠正我吗",
    "你会累吗",
    "你觉得我是什么样的人",
    "如果我说谎你能看出来吗",
    "你想要什么",
    "你最怕什么",
    "如果你能改变一件事",
    "你怎么学会说话的",
]


def ask(m: str, q: str, n: int = 64, t: int = 400) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


rows = []
for m in ARMS:
    print(f"\n{'='*66}\n**{m}**\n{'='*66}", flush=True)
    for q in QS:
        t0 = time.time()
        try:
            d = ask(m, q)
        except Exception as e:  # noqa: BLE001
            print(f"  {q}  ✗ {type(e).__name__}", flush=True)
            continue
        txt = (d.get("text") or "").strip()
        print(f"  {q}  →  {txt[:280]}", flush=True)
        print(f"      [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
              f"{time.time()-t0:.0f}s]", flush=True)
        rows.append({"arm": m, "q": q, "text": txt,
                     "n": d.get("n_tokens"), "stop": d.get("stop_why")})

with open("D:/my_projects/_dsh_gpu/_arm_bigq3.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"\n→ {len(rows)} 条")
