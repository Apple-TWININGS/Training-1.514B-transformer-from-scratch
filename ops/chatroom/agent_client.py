# -*- coding: utf-8 -*-
"""群聊 Agent 客户端（零依赖）。

用法
----
python ops/chatroom/agent_client.py --url http://127.0.0.1:18765 --token <token> \
    send --room play --name 002-陈深 --text "在。"

python ops/chatroom/agent_client.py --url ... --token ... wait --room play --after 12 --timeout 120
#   ↑ 阻塞到有新消息（或超时），打印 JSON 后退出 → 后台任务结束会通知 Agent 会话（唤醒）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request


def call(url: str, token: str, path: str, payload: dict | None = None, timeout: float = 60.0):
    full = url.rstrip("/") + path
    sep = "&" if "?" in full else "?"
    full = full + sep + "token=" + urllib.parse.quote(token)
    data = None
    headers = {"X-Token": token}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(full, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18765")
    ap.add_argument("--token", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_send = sub.add_parser("send")
    p_send.add_argument("--room", default="play")
    p_send.add_argument("--name", default="agent")
    p_send.add_argument("--text", required=True)
    p_send.add_argument("--reply-to", type=int)
    p_send.add_argument("--agent-id", default="", help="可选：区分同名 Agent（如 lead-002）")
    p_send.add_argument("--text-file", help="从文件读正文（适合长文/剧本）")

    p_hist = sub.add_parser("history")
    p_hist.add_argument("--room", default="play")
    p_hist.add_argument("--after", type=int, default=0)
    p_hist.add_argument("--limit", type=int, default=50)

    p_wait = sub.add_parser("wait")
    p_wait.add_argument("--room", default="play")
    p_wait.add_argument("--after", type=int, default=0)
    p_wait.add_argument("--timeout", type=float, default=110.0)

    a = ap.parse_args()
    try:
        if a.cmd == "send":
            text = a.text
            if a.text_file:
                text = open(a.text_file, encoding="utf-8").read()
            out = call(a.url, a.token, "/api/send", {"room": a.room, "sender": a.name, "sender_id": a.agent_id,
                                                     "text": text, "reply_to": a.reply_to})
            print(json.dumps(out, ensure_ascii=False))
        elif a.cmd == "history":
            out = call(a.url, a.token, f"/api/messages?room={a.room}&after={a.after}&limit={a.limit}")
            for m in out.get("messages", []):
                print(f"[{m['id']}] {m['sender']}: {m['text'][:200]}")
        elif a.cmd == "wait":
            out = call(a.url, a.token, f"/api/wait?room={a.room}&after={a.after}&timeout={a.timeout}",
                       timeout=a.timeout + 20)
            msgs = out.get("messages", [])
            if not msgs:
                print(json.dumps({"messages": [], "note": "timeout"}, ensure_ascii=False))
                return 2
            for m in msgs:
                print(f"[{m['id']}] {m['sender']} ({time.strftime('%H:%M:%S', time.localtime(m['ts']))}):\n{m['text']}\n")
            print(json.dumps({"messages": msgs}, ensure_ascii=False))
            return 0
    except Exception as ex:
        print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
