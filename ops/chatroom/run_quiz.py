# -*- coding: utf-8 -*-
"""固化的"五个方向小测验"：代码 / 知识 / 安全 / 领域 / 工具。

从 quiz_bank.jsonl 取题，按 bot 轮流点名，发到 chatroom 指定房间，
等待回复并保存 transcript（JSON）供人工或 LLM 评分。

用法：
    python ops/chatroom/run_quiz.py --bots 小深,小安,小法 --room eval --wait 90
    python ops/chatroom/run_quiz.py --bots 小深 --dry-run
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
BANK = ROOT / "quiz_bank.jsonl"
TOKEN_PATH = ROOT / "chatroom_token.txt"
DEFAULT_URL = "http://127.0.0.1:18765"


def api(base: str, token: str, path: str, payload=None):
    full = base.rstrip("/") + path + ("&" if "?" in path else "?") + "token=" + urllib.parse.quote(token)
    data = None
    headers = {"X-Token": token}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(full, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--token", default=None)
    ap.add_argument("--room", default="eval")
    ap.add_argument("--bots", default="小深,小安,小法")
    ap.add_argument("--sender", default="002-陈深")
    ap.add_argument("--gap", type=float, default=1.2)
    ap.add_argument("--wait", type=float, default=90.0)
    ap.add_argument("--out", default=".cache/quiz_result.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    token = a.token or TOKEN_PATH.read_text(encoding="utf-8").strip()
    bots = [b.strip() for b in a.bots.split(",") if b.strip()]
    items = [json.loads(l) for l in BANK.open(encoding="utf-8") if l.strip()]

    msgs = api(a.url, token, f"/api/messages?room={a.room}&after=0&limit=2000")["messages"]
    start_id = max([m["id"] for m in msgs] or [0])
    plan = []
    for i, it in enumerate(items):
        bot = bots[i % len(bots)]
        plan.append({"id": it["id"], "dim": it["dim"], "bot": bot,
                     "q": it["q"], "answer": it["answer"], "rubric": it["rubric"]})

    if a.dry_run:
        for p in plan:
            print(f"[{p['dim']}] {p['bot']} <- {p['q']}")
        return 0

    api(a.url, token, "/api/send", {"room": a.room, "sender": a.sender,
                                    "text": f"小测验开始（{len(items)} 题，按名字点名，答错不丢人、别编）。"})
    for p in plan:
        sent = api(a.url, token, "/api/send", {"room": a.room, "sender": a.sender,
                                               "text": f"{p['bot']}，[{p['dim']}] {p['q']}"})
        p["sent_id"] = sent["message"]["id"]
        time.sleep(a.gap)

    time.sleep(a.wait)
    new = api(a.url, token, f"/api/messages?room={a.room}&after={start_id}&limit=2000")["messages"]
    replies = [m for m in new if m["sender"] in bots]
    for p in plan:
        p["replies"] = [m["text"] for m in replies if m.get("reply_to") == p.get("sent_id")]
    out = {"room": a.room, "start_id": start_id, "plan": plan, "raw": new}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {a.out} | 新消息 {len(new)} 条 | bot 回复 {len(replies)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
