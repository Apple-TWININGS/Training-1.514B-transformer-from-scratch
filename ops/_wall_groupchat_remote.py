# -*- coding: utf-8 -*-
"""群聊（含"在盒子上的臂"）：我 + L6/L4（盒子 GPU）+ xlv16/xlv17（本机），轮流说，实时上墙。

为什么要走 SSH：L6/L4 的权重在老盒子，本机没有；它们的答案通过 `_answer_once.py`
在 GPU 上生成后拎回来。代价是每轮多十几秒，换来"群里真的有一条 30% 分档的模型"。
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

WALL = "http://127.0.0.1:8765/wall/say"
PY = r"C:\Users\wangx37\AppData\Local\Python\bin\python.exe"
REMOTE = {"L6": "/root/autodl-tmp/_lesson/L6.pt", "L4": "/root/autodl-tmp/_lesson/L4.pt",
          "L3": "/root/autodl-tmp/_lesson/L3.pt", "L2": "/root/autodl-tmp/_lesson/L2.pt"}
TOPICS = [
    "今晚火锅店打烊了，主人还没吃上饭，你们几个怎么办？",
    "如果只能让主人记住一句话，你想让他记住哪句？",
    "主人今天被领导骂了，回家一句话也没说。",
]


def say(**kw) -> None:
    kw.setdefault("t", time.strftime("%H:%M:%S"))
    body = json.dumps(kw, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(WALL, data=body,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:                                  # noqa: BLE001
        print(f"  （推墙失败 {type(e).__name__}）")


def remote_answer(arm: str, prompt: str) -> str:
    """把题面传到盒子、在 GPU 上跑一句、把答案拿回来。"""
    local = pathlib.Path(tempfile.gettempdir()) / f"_wall_{arm}.txt"
    local.write_text(prompt, encoding="utf-8")
    subprocess.run([PY, "ssh_run.py", "--env", "gpu.env.oldbox", "put", str(local),
                    "/root/autodl-tmp/_lesson/_wall_prompt.txt"],
                   cwd=str(G), capture_output=True, timeout=180)
    script = G / "_answer_once_run.sh"
    script.write_text(
        "cd /root/autodl-tmp && PYTHONPATH=/root/autodl-tmp/rf "
        f"/root/miniconda3/bin/python -u /root/autodl-tmp/_answer_once.py "
        f"{REMOTE[arm]} /root/autodl-tmp/_lesson/_wall_prompt.txt 2>/dev/null\n",
        encoding="ascii")
    out = subprocess.run([PY, "ssh_run.py", "--env", "gpu.env.oldbox", "-f", str(script)],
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
    ap.add_argument("--topic", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--arms", default="L6,xlv16,L4,xlv17")
    a = ap.parse_args()

    import webchat  # noqa: PLC0415
    from research.reply_quality import is_gibberish  # noqa: PLC0415

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    topic = TOPICS[a.topic % len(TOPICS)]
    say(type="sys", text="──── 群聊开始：我 + " + " · ".join(arms) + "（L* 在盒子 GPU 上）────")
    say(who="我", q=topic, a="（抛给你们几个，谁先说都行）", ok=None, note="开场")

    said: list[tuple[str, str]] = []
    for rnd in range(a.rounds):
        for arm in arms:
            ctx = "".join(f"{n} 说：{t}\n" for n, t in said)
            prompt = (f"问：{topic}\n{ctx}答：") if ctx else (f"问：{topic}\n答：")
            try:
                ans = remote_answer(arm, prompt) if arm in REMOTE else local_answer(arm, prompt, webchat)
            except Exception as e:                          # noqa: BLE001
                say(type="sys", text=f"{arm} 出错：{type(e).__name__}")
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
            elif any(t and t in ans for _, t in said if len(t) > 6):
                note = "抄了上一个人"
            elif len(ans) <= 12:
                note = "短而准"
            said.append((arm, ans or "（空）"))
            say(arm=arm, who=arm, q=f"第 {rnd + 1} 轮", a=ans or "（空）", ok=None, note=note)
            print(f"[{rnd + 1}] {arm}: {ans[:70]}  {note}", flush=True)
    say(type="sys", text="──── 群聊结束 ────")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
