"""问每个臂同样几个普通问题，把它们实际说的话摆出来对比。

## 为什么要看这个，而不是看复读率

用户 2026-10-23：「不测复读率了，看看那些被炼坏的 SFT 孩子对普通问题答的怎么样」。
数字（复读 26.3% / 84.7%）能说明「坏」，但说明不了**坏成什么样**。
金句臂的价值恰恰在「它曾经说人话」—— 要看原话，不是看指标。

## ⚠️ 一个必须防的坑

`webchat.py` 的 `/ask` 对**不认识的 model 键会静默回落到默认臂**（文件里记过这个 bug）。
所以每个响应都要核对 `d["model"]`（或返回里带的臂名）是否等于我请求的那个，
不等就标 `⚠️回落`，否则我会把 A 臂的话当成 B 臂的结论。

用法：
    python -u _ask_arms.py                      # 默认问题集
    python -u _ask_arms.py --q "你有梦想吗"
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

URL = "http://127.0.0.1:8765/ask"

#: 要问的臂（名要和页面按钮一致）
ARMS = [
    # 500M S 链
    "M500L_S11", "M500L_S12", "M500L_REPAIR", "M500L_S14", "M500L_S15",
    # XL 336M 金句臂
    "sftXL-v3", "sftXL-v2", "sftXL-v3yuwen", "sftXL-v3novel", "sftXL-v3multi",
    # 250M
    "sft250m-r22L", "sft250m-r4c",
    # 补课线 / N336
    "L6", "N336_S10",
]

QUESTIONS = ["你是谁", "你有梦想吗", "你叫什么名字"]


def ask(model: str, prompt: str, n: int = 48, timeout: int = 300) -> dict:
    body = json.dumps({"prompt": prompt, "model": model, "n": n,
                       "native": False, "no_repeat": 0,
                       "rep_penalty": 1.0}).encode("utf-8")
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default="", help="只问这一个问题")
    ap.add_argument("--arms", default="", help="逗号分隔，覆盖默认臂列表")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    arms = a.arms.split(",") if a.arms else ARMS
    qs = [a.q] if a.q else QUESTIONS

    rows = []
    for model in arms:
        for q in qs:
            t0 = time.time()
            try:
                d = ask(model, q, n=a.n)
            except Exception as e:  # noqa: BLE001
                print(f"\n### {model}  ·  {q}\n  ✗ 请求失败：{type(e).__name__}: {e}",
                      flush=True)
                rows.append({"model": model, "q": q, "err": str(e)})
                continue
            got = d.get("model") or d.get("arm") or d.get("used") or ""
            text = (d.get("text") or d.get("answer") or "").strip()
            meta = {k: d.get(k) for k in ("n_tok", "stop", "rep", "fallback") if k in d}
            flag = "" if (not got or got == model) else f"  ⚠️回落({got})"
            el = time.time() - t0
            print(f"\n### {model}  ·  问「{q}」  [{el:.1f}s]{flag}", flush=True)
            print(f"  {text[:260]!r}", flush=True)
            print(f"  {meta}", flush=True)
            rows.append({"model": model, "q": q, "text": text, "meta": meta,
                         "got": got, "flag": flag})

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        print(f"\n→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
