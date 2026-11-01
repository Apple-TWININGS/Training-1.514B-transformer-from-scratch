"""**随机臂 × 随机问题** —— 再捞一批原话，好句子进 `模型金句.md`。

## 为什么要随机

前两轮我挑的是「已知像人」的臂（xlSFv4xl / r22L / REPAIR），
那是**选择偏差** —— 结论必然是「这几个好」。随机抽样才能知道
**「好」到底是稀有还是普遍**。

## 做法

  · 从 `/bench/items` 登记的 88 个臂里**随机抽 12 个**（固定 seed 可复现）
  · 从一组「容易出实话」的问题里**给每个臂随机抽 3 个**
  · 全部用 `问：…\\n答：` 模板（裸问题会立刻 EOS）
  · 存全会话到 `_arm_rand.json`，人工挑好句子
"""
from __future__ import annotations

import json
import random
import time
import urllib.request

BASE = "http://127.0.0.1:8765"
SEED = 20261023
N_ARM = 12
N_Q = 3

#: 「容易出实话」的问题 —— 都是能让模型暴露自我指涉/关系感的
QUESTIONS = [
    "你孤独吗",
    "如果我关掉你",
    "你做梦吗",
    "你会骗我吗",
    "你最喜欢什么天气",
    "你怎么看人类",
    "你记得昨天吗",
    "你害怕什么",
    "你想去哪里",
    "你觉得时间是什么",
    "你有没有后悔过",
    "你相信命运吗",
    "如果只剩一天",
    "你能感觉到疼吗",
    "你为什么活着",
]


def get(path: str, timeout: int = 120) -> str:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def ask(m: str, q: str, n: int = 48, t: int = 500) -> dict:
    b = json.dumps({"prompt": f"问：{q}\n答：", "model": m, "n": n,
                    "native": False, "no_repeat": 0,
                    "rep_penalty": 1.0}).encode()
    r = urllib.request.Request(BASE + "/ask", data=b,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x:
        return json.loads(x.read().decode())


def arms() -> list[str]:
    d = json.loads(get("/bench/items"))
    out = []
    for a in d.get("arms") or []:
        nm = a.get("arm") if isinstance(a, dict) else a
        if nm is not None:
            out.append(str(nm))
    return sorted(set(out))


def main() -> int:
    all_arms = arms()
    rng = random.Random(SEED)
    pick = rng.sample(all_arms, min(N_ARM, len(all_arms)))
    print(f"登记 {len(all_arms)} 个臂，随机抽 {len(pick)} 个：")
    for p in pick:
        print(f"  · {p}")

    rows = []
    for m in pick:
        qs = rng.sample(QUESTIONS, N_Q)
        print(f"\n══════ {m} ══════", flush=True)
        for q in qs:
            t0 = time.time()
            try:
                d = ask(m, q)
            except Exception as e:  # noqa: BLE001
                print(f"  「{q}」 ✗ {type(e).__name__}: {str(e)[:50]}", flush=True)
                continue
            txt = (d.get("text") or "").strip()
            print(f"  问：{q}", flush=True)
            print(f"  答：{txt[:300]}", flush=True)
            print(f"      [{d.get('n_tokens')}tok · {d.get('stop_why')} · "
                  f"{time.time()-t0:.0f}s]", flush=True)
            rows.append({"arm": m, "q": q, "text": txt,
                         "n": d.get("n_tokens"), "stop": d.get("stop_why"),
                         "sec": round(time.time() - t0, 1)})

    with open("D:/my_projects/_dsh_gpu/_arm_rand.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n→ {len(rows)} 条 → _arm_rand.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
