# -*- coding: utf-8 -*-
"""给网页聊天接口发几个短问候，看各臂是不是在"说胡话"。

用法：python ops/chat_probe.py --arms L6 L8 N336S6 M500L_S8 --prompts 你好 在吗 今天好累
"""
from __future__ import annotations

import argparse
import json
import urllib.request

URL = "http://127.0.0.1:8765/chat/stream"


def ask(arm: str, prompt: str, timeout: int = 300) -> tuple[str, str]:
    body = json.dumps({"model": arm, "prompt": prompt}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    text, stop = "", ""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:                            # noqa: BLE001
                continue
            if d.get("t") == "end":
                text = d.get("text") or text
                stop = str((d.get("meta") or {}).get("stop_why") or "")
            elif d.get("t") == "err":
                return "(err) " + str(d.get("error"))[:80], "err"
    return text, stop


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--prompts", nargs="+", default=["你好", "在吗", "今天好累"])
    a = ap.parse_args()
    for arm in a.arms:
        print(f"\n===== {arm} =====")
        for p in a.prompts:
            try:
                t, stop = ask(arm, p)
            except Exception as exc:                     # noqa: BLE001
                t, stop = f"(请求失败 {type(exc).__name__}: {str(exc)[:60]})", "err"
            flag = "✓" if 6 <= len(t) <= 200 and "err" not in stop else "✗"
            print(f"  {flag} 问：{p}\n    答（{len(t)} 字 / {stop or '-'}）：{t[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
