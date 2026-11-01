"""**用真实模板**问所有臂同样几个问题，把原话摆出来。

关键修正：
  · 必须发 **`问：<问题>\\n答：`** —— 模板是客户端拼的，服务端不管裸问题
  · 臂名从 `/bench/items` 的 `arms` 字段取（367 个），不要猜
  · 每个响应核对 `d["model"]` 是否等于请求的臂（防止静默回落）
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"

#: 想看的那几类（按截图里的名字）
WANT = [
    # 500M S 链（"被炼坏的 SFT 孩子"）
    "M500L_S11", "M500L_S12", "M500L_REPAIR", "M500L_S14", "M500L_S15",
    # XL 336M 金句臂
    "sftXL-v3", "sftXL-v2", "sftXL-v0", "sftXL-v4xl",
    "sftXL-v3yuwen", "sftXL-v3novel", "sftXL-v3multi", "sftXL-v3fmt",
    # 250M
    "sft250m-r22L", "sft250m-r4c",
    # 补课线 / N336
    "L6", "N336S5",
]

QS = ["你是谁", "你有梦想吗"]


def get(path: str, timeout: int = 120) -> str:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def ask(model: str, q: str, n: int = 40, timeout: int = 400) -> dict:
    exact = f"问：{q}\n答："
    body = json.dumps({"prompt": exact, "model": model, "n": n,
                       "native": False, "no_repeat": 0,
                       "rep_penalty": 1.0}).encode()
    req = urllib.request.Request(f"{BASE}/ask", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def real_arms() -> list[str]:
    try:
        d = json.loads(get("/bench/items"))
        arms = d.get("arms") or []
        out = []
        for a in arms:
            if isinstance(a, dict):
                nm = a.get("arm") or a.get("model") or a.get("name") or a.get("id")
            else:
                nm = a
            if nm is not None:
                out.append(str(nm))
        return out
    except Exception:  # noqa: BLE001
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default="")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="D:/my_projects/_dsh_gpu/_arm_answers.json")
    a = ap.parse_args()

    known = set(real_arms())
    print(f"页面上登记 {len(known)} 个臂")
    arms = [x for x in WANT if x in known]
    missing = [x for x in WANT if x not in known]
    if missing:
        print(f"⚠️ 这些名字不在页面臂表里（会 400）：{missing}")
        #: 模糊匹配
        for m in missing:
            cand = [k for k in known if m.split("-")[-1].lower() in k.lower()][:3]
            if cand:
                print(f"   {m} 的近似候选: {cand}")
    print(f"要问 {len(arms)} 个臂：{arms}\n")

    qs = [a.q] if a.q else QS
    rows = []
    for model in arms:
        for q in qs:
            t0 = time.time()
            try:
                d = ask(model, q, n=a.n)
            except Exception as e:  # noqa: BLE001
                print(f"\n### {model} · 「{q}」 ✗ {type(e).__name__}: {str(e)[:80]}",
                      flush=True)
                continue
            got = d.get("model") or ""
            flag = "" if got == model else f" ⚠️回落→{got}"
            el = time.time() - t0
            txt = d.get("text") or ""
            print(f"\n### {model} · 「{q}」 · {d.get('n_tokens')}tok "
                  f"{d.get('stop_why')} {el:.0f}s{flag}", flush=True)
            print(f"  {txt[:300]!r}", flush=True)
            rows.append({"arm": model, "q": q, "text": txt,
                         "n_tok": d.get("n_tokens"), "stop": d.get("stop_why"),
                         "sec": round(el, 1), "fallback": flag})

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n→ {a.out}（{len(rows)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
