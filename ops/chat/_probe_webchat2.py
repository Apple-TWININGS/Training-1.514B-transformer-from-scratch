"""修正版：**按页面的真实模板提问**，并从真实接口取臂清单。

## 上一版错在哪

| 错 | 现象 | 原因 |
|---|---|---|
| 没拼模板 | 输出 `''`、`n_tokens 0`、`stop_why eos` | 臂是在 `问：…\\n答：` 上训的；模板由**客户端 JS 拼**，服务端不管 |
| 臂键猜错 | HTTP 400 | 页面臂列表来自 JSON 接口，不是 HTML 里的 `data-model` |
"""
from __future__ import annotations

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"


def get(path: str, timeout: int = 120):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def ask_raw(prompt_exact: str, model: str, n: int = 48, timeout: int = 300) -> dict:
    body = json.dumps({"prompt": prompt_exact, "model": model, "n": n,
                       "native": False, "no_repeat": 0,
                       "rep_penalty": 1.0}).encode()
    req = urllib.request.Request(f"{BASE}/ask", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def find_arms() -> list[dict]:
    """从几个候选接口里找臂清单。"""
    for path in ("/bench/leaderboard", "/bench/items", "/arms", "/api/arms",
                 "/wall/events"):
        try:
            s = get(path)
        except Exception:  # noqa: BLE001
            continue
        try:
            d = json.loads(s)
        except Exception:  # noqa: BLE001
            continue
        print(f"  ✓ {path} 返回 JSON（{len(s):,} 字节）")
        if isinstance(d, dict):
            print(f"    顶层键: {sorted(d)[:14]}")
            for k in ("arms", "rows", "items", "leaderboard", "models"):
                if k in d and isinstance(d[k], list):
                    return d[k]
        if isinstance(d, list):
            return d
    return []


def main() -> int:
    print("=" * 78)
    print("① 用真实模板复查（问：你是谁\\n答：）")
    print("=" * 78)
    for model in ("M500L_S11", "M500L_S12"):
        try:
            d = ask_raw("问：你是谁\n答：", model, n=40)
            print(f"\n  [{model}] n_tokens={d.get('n_tokens')} "
                  f"stop={d.get('stop_why')} {d.get('total_s')}s")
            print(f"    text = {d.get('text')!r}")
        except Exception as e:  # noqa: BLE001
            print(f"\n  [{model}] ✗ {type(e).__name__}: {e}")

    print()
    print("=" * 78)
    print("② 找真实臂清单")
    print("=" * 78)
    arms = find_arms()
    if arms:
        print(f"\n  共 {len(arms)} 条")
        names = []
        for a in arms[:80]:
            if isinstance(a, dict):
                nm = a.get("model") or a.get("arm") or a.get("name") or a.get("id")
                if nm:
                    names.append(nm)
            elif isinstance(a, str):
                names.append(a)
        print("  臂名（前 60）：")
        for i in range(0, min(len(names), 60), 6):
            print("    " + "  ".join(f"{x:20s}" for x in names[i:i + 6]))
        open("D:/my_projects/_dsh_gpu/_arms.json", "w", encoding="utf-8").write(
            json.dumps(names, ensure_ascii=False, indent=1))
        print(f"\n  已存 D:/my_projects/_dsh_gpu/_arms.json（{len(names)} 个）")
    else:
        print("  ✗ 没找到臂清单接口")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
