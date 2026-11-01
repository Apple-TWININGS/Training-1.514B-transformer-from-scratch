# -*- coding: utf-8 -*-
"""由**我**主导的群聊：我发言 → 它们回 → 我再接 → … 全程广播到 `/wall`。

和 `_wall_groupchat_remote.py` 的区别：那个是"一轮问完就结束"，这个是**逐回合**的，
每回合我都能看到它们刚才说了什么，再决定下一句说什么（真闲聊、真带节奏）。

三种用法：
    python ops/_wall_session.py host "我的台词"                       # 我说一句
    python ops/_wall_session.py turn --arms L6,xlv16 --prompt "..."   # 它们各回一句（带上下文）
    python ops/_wall_session.py last                                 # 看刚才谁说了什么
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.request

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
sys.path.insert(0, str(G))

BASE = "http://127.0.0.1:8765"
PY = r"C:\Users\wangx37\AppData\Local\Python\bin\python.exe"
REMOTE = {"L6": "/root/autodl-tmp/_lesson/L6.pt", "L5": "/root/autodl-tmp/_lesson/L5.pt",
          "L4": "/root/autodl-tmp/_lesson/L4.pt", "L3": "/root/autodl-tmp/_lesson/L3.pt"}


def post(**kw) -> None:
    kw.setdefault("t", time.strftime("%H:%M:%S"))
    body = json.dumps(kw, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(BASE + "/wall/say", data=body,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:                                  # noqa: BLE001
        print(f"  （推墙失败 {type(e).__name__}）")


def history(n: int = 8) -> list[dict]:
    try:
        raw = urllib.request.urlopen(BASE + "/wall/hist", timeout=10).read()
        msgs = json.loads(raw.decode("utf-8"))
    except Exception:                                       # noqa: BLE001
        return []
    return [m for m in msgs if m.get("type") != "sys"][-n:]


def remote_answer(arm: str, prompt: str) -> str:
    f = pathlib.Path(tempfile.gettempdir()) / f"_ws_{arm}.txt"
    f.write_text(prompt, encoding="utf-8")
    subprocess.run([PY, "ssh_run.py", "--env", "gpu.env.oldbox", "put", str(f),
                    "/root/autodl-tmp/_lesson/_wall_prompt.txt"],
                   cwd=str(G), capture_output=True, timeout=180)
    sh = G / "_ws_run.sh"
    sh.write_text("cd /root/autodl-tmp && PYTHONPATH=/root/autodl-tmp/rf "
                  f"/root/miniconda3/bin/python -u /root/autodl-tmp/_answer_once.py "
                  f"{REMOTE[arm]} /root/autodl-tmp/_lesson/_wall_prompt.txt 2>/dev/null\n",
                  encoding="ascii")
    out = subprocess.run([PY, "ssh_run.py", "--env", "gpu.env.oldbox", "-f", str(sh)],
                         cwd=str(G), capture_output=True, timeout=600)
    return out.stdout.decode("utf-8", "replace").strip()


def local_answer(arm: str, prompt: str, webchat) -> str:
    with webchat._LOCK:
        model, bundle, eos_id = webchat._load(arm)
        evs = list(webchat._gen_events(model, bundle, prompt, 96, 3, temp=0.0, seed=1,
                                       eos_id=eos_id, rep_penalty=1.0, stream=False))
        return next((p[0] for k, p in evs if k == "done"), "").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["host", "turn", "last"])
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--arms", default="L6,xlv16,L4")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--ctx", type=int, default=6, help="带几行上下文给它们看")
    a = ap.parse_args()

    if a.cmd == "host":
        post(who="我", q="", a=a.text, ok=None, note="")
        print(f"我: {a.text}")
        return 0

    if a.cmd == "last":
        for m in history(a.ctx + 4):
            who = m.get("who") or m.get("arm") or "?"
            print(f"  [{who}] {m.get('a','')[:110]}")
        return 0

    import webchat  # noqa: PLC0415
    from research.reply_quality import is_gibberish  # noqa: PLC0415

    prompt_txt = a.prompt or a.text
    ctx_lines = []
    for m in history(a.ctx):
        who = m.get("who") or m.get("arm") or "?"
        body = (m.get("a") or "").split("（")[0].strip()
        if body:
            ctx_lines.append(f"{who} 说：{body}")
    ctx = ("\n".join(ctx_lines) + "\n") if ctx_lines else ""
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        prompt = f"问：{prompt_txt}\n{ctx}答："
        try:
            ans = remote_answer(arm, prompt) if arm in REMOTE else local_answer(arm, prompt, webchat)
        except Exception as e:                              # noqa: BLE001
            post(type="sys", text=f"{arm} 出错：{type(e).__name__}")
            continue
        ans = (ans or "").strip()
        if is_gibberish(ans)[0]:
            print(f"  {arm}: （胡言乱语，已略：{is_gibberish(ans)[1]}）", flush=True)
            continue
        note = ""
        if not ans:
            note = "没说话"
        elif looks_garbled(ans):
            note = "解码残片"
        elif any((m.get("a") or "")[:20] and (m.get("a") or "")[:20] in ans
                 for m in history(6) if (m.get("who") or "") != arm):
            note = "抄了上一个人"
        elif len(ans) <= 12:
            note = "短而准"
        post(arm=arm, who=arm, q=prompt_txt[:40], a=ans or "（空）", ok=None, note=note)
        print(f"  {arm}: {ans[:90]}  {note}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
