"""探清 webchat 的 /ask 真实契约 + 页面上的真实臂键。

上一版猜的字段名（text/answer）是空的，臂名（sftXL-v3 / sft250m-r22L）也 400 ——
说明**页面用的键和我猜的不一样**。这个脚本做两件事：

  ① 发一个裸请求，把响应 JSON 的**全部键**打出来
  ② 抓页面 HTML，从按钮里提取**真实臂键**
"""
from __future__ import annotations

import json
import re
import urllib.request

BASE = "http://127.0.0.1:8765"


def main() -> int:
    print("=" * 78)
    print("① /ask 的响应结构（发一个已知能用的臂）")
    print("=" * 78)
    for model in ("M500L_S11", "M500L.latest"):
        body = json.dumps({"prompt": "你是谁", "model": model, "n": 24,
                           "native": False, "no_repeat": 0,
                           "rep_penalty": 1.0}).encode()
        req = urllib.request.Request(f"{BASE}/ask", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read().decode())
            print(f"\n  [{model}] 响应的键: {sorted(d)}")
            for k, v in d.items():
                s = str(v)
                print(f"    {k:14s} = {s[:160]!r}")
        except Exception as e:  # noqa: BLE001
            print(f"\n  [{model}] ✗ {type(e).__name__}: {e}")

    print()
    print("=" * 78)
    print("② 页面上的真实臂键（从 HTML 里提）")
    print("=" * 78)
    try:
        with urllib.request.urlopen(f"{BASE}/", timeout=120) as r:
            html = r.read().decode("utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ 取页面失败：{e}")
        return 1

    print(f"  HTML {len(html):,} 字节")
    #: 臂键通常出现在 data-model= / data-arm= / model:'xxx' / ARM='xxx' 里
    pats = [
        r'data-model="([^"]+)"', r"data-model='([^']+)'",
        r'data-arm="([^"]+)"', r'model:"([^"]+)"', r"model:'([^']+)'",
        r'ARM[A-Z_]*\s*=\s*"([^"]+)"',
    ]
    keys: list[str] = []
    for p in pats:
        for m in re.findall(p, html):
            if m not in keys:
                keys.append(m)
    print(f"  提出 {len(keys)} 个候选键：")
    for k in keys:
        print(f"    {k}")

    #: 再找一个显式的臂清单（很多页面会写成数组）
    arr = re.findall(r'\[(?:\s*"[^"]{1,40}",?\s*){3,}\]', html)
    for a in arr[:3]:
        print(f"\n  候选数组: {a[:300]}")

    #: 把 HTML 存一份，方便人工看
    open("D:/my_projects/_dsh_gpu/_page.html", "w", encoding="utf-8").write(html)
    print("\n  HTML 已存到 D:/my_projects/_dsh_gpu/_page.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
