"""可验证奖励的 DPO 偏好对：算式题，对=chosen / 错=rejected。

为什么选算式
------------
答案是整数，**程序可判**，不需要人工也不需要判官，因此不会引入判官偏见。
这是三条偏好数据来源里最硬的一条。

做法
----
① 生成 N 道简单算式（两位数±两位数、一位数×两位数 —— 太难的题 250M 做不出来，配不出对）
② 每题用 temp=0.9 采 K 条（不同 seed），解析答案里最后出现的整数
③ 有对也有错 → 构成 (prompt, chosen, rejected)
④ 全判错/全判对 → 丢弃（无法构成偏好）

在 worker 上跑（那台有 KV cache，约 10 tok/s）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import time
import urllib.request

PAGE = "http://127.0.0.1:8765/ask"
OUT = pathlib.Path(r"D:\from-laptop\dpo-math-verifiable.json")


def ask(prompt: str, temp: float, seed: int, model: str, n: int = 48) -> dict:
    #: ⚠️ 必须带 model：不带的话页面回落到默认臂（r22L），它对算式题会立刻吐 EOS
    body = json.dumps({"model": model, "prompt": prompt, "tpl": "qa", "n": n,
                       "temp": temp, "seed": seed}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(PAGE, data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def last_int(text: str) -> int | None:
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=200)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--model", default="M500L_S12")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    pairs, tried = [], 0
    stats = {"all_right": 0, "all_wrong": 0, "pairable": 0, "no_answer": 0}

    for i in range(a.problems):
        kind = rng.choice(["add", "add", "sub", "mul"])
        if kind == "add":
            x, y = rng.randint(10, 99), rng.randint(10, 99)
            ans = x + y
            q = f"{x} + {y} 等于多少？只回答数字。"
        elif kind == "sub":
            x, y = rng.randint(30, 99), rng.randint(10, 29)
            ans = x - y
            q = f"{x} - {y} 等于多少？只回答数字。"
        else:
            x, y = rng.randint(2, 9), rng.randint(11, 29)
            ans = x * y
            q = f"{x} × {y} 等于多少？只回答数字。"

        good, bad = [], []
        for s in range(a.samples):
            tried += 1
            try:
                r = ask(q, temp=0.9, seed=a.seed * 1000 + i * 10 + s, model=a.model)
            except Exception as e:  # noqa: BLE001
                print(f"  [{i+1}] 请求失败 {type(e).__name__}", flush=True)
                continue
            txt = (r.get("text") or "").strip()
            got = last_int(txt) if txt else None
            if got is None:
                stats["no_answer"] += 1
                continue
            if got == ans:
                good.append(txt)
            else:
                bad.append(txt)

        if good and bad:
            stats["pairable"] += 1
            pairs.append({"prompt": q, "chosen": good[0], "rejected": bad[0],
                          "answer": ans, "kind": kind})
        elif good:
            stats["all_right"] += 1
        else:
            stats["all_wrong"] += 1

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{a.problems}] 可配 {stats['pairable']} · "
                  f"全对 {stats['all_right']} · 全错 {stats['all_wrong']} · "
                  f"无答案 {stats['no_answer']}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"pairs": pairs, "stats": stats,
                               "samples_per_problem": a.samples,
                               "requests": tried, "model": a.model},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    tot = max(1, stats["pairable"] + stats["all_right"] + stats["all_wrong"])
    print(f"\n完成：{len(pairs)} 对 · 可配率 {stats['pairable']/tot*100:.1f}%")
    print(f"  {stats}")
    print(f"写出 {OUT}（{OUT.stat().st_size/1e6:.2f} MB）")


if __name__ == "__main__":
    main()
