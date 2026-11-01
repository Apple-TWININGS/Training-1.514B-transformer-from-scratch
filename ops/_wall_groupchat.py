# -*- coding: utf-8 -*-
"""**群聊**：我 + 几条最好的小模型，轮着说，实时广播到 `/wall`。

规则（也是这次想看的东西）：
- 我先抛一个问题；
- 每条模型**能看到前面说过的话**（把它们塞进题面：`xx 说：…`），再看它接不接得上；
- 全都推到墙上，谁说什么一目了然。

看的是三件事：
1. 它会不会**只答自己那句**（无视别人）；
2. 会不会**抄上一个人的话**；
3. 有没有哪句真的接住了群聊的语境。

用法：python ops/_wall_groupchat.py [--topic 0] [--rounds 2]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.request

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
sys.path.insert(0, str(G))

WALL = "http://127.0.0.1:8765/wall/say"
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--arms", default="L6,L4,xlv16,xlv17")
    a = ap.parse_args()

    import webchat  # noqa: PLC0415
    from research.bench_judge import looks_garbled  # noqa: PLC0415

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    topic = TOPICS[a.topic % len(TOPICS)]

    say(type="sys", text="──── 群聊开始（我 + " + " · ".join(arms) + "）────")
    say(who="我", q=topic, a="（我把这句抛给你们几个，谁先说都行）", ok=None, note="开场")

    said: list[tuple[str, str]] = []
    for rnd in range(a.rounds):
        for arm in arms:
            ctx = "".join(f"{n} 说：{t}\n" for n, t in said)
            prompt = ("问：" + topic + "\n" + ctx + "答：") if ctx else ("问：" + topic + "\n答：")
            try:
                with webchat._LOCK:
                    model, bundle, eos_id = webchat._load(arm)
                    evs = list(webchat._gen_events(model, bundle, prompt, 96, 3, temp=0.0,
                                                   seed=1, eos_id=eos_id, rep_penalty=1.0,
                                                   stream=False))
                    text = next((p[0] for k, p in evs if k == "done"), "")
            except Exception as e:                          # noqa: BLE001
                say(type="sys", text=f"{arm} 载入失败：{type(e).__name__}")
                continue
            text = (text or "").strip()
            note = ""
            if looks_garbled(text):
                note = "解码残片"
            elif any(t and t in text for _, t in said if len(t) > 6):
                note = "抄了上一个人"
            elif said and not any(w in text for w in ("主人", "你", "火锅", "记住", "领导")):
                note = "没接住上下文"
            elif len(text) <= 12:
                note = "短而准"
            said.append((arm, text or "（空）"))
            say(arm=arm, who=arm, q=f"第 {rnd + 1} 轮", a=text or "（空）",
                ok=None, note=f"{note} 停因 {evs[-1][1][1].get('stop_why') if evs else '?'}")
            print(f"[{rnd + 1}] {arm}: {text[:70]}  {note}", flush=True)
    say(type="sys", text="──── 群聊结束 ────")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
