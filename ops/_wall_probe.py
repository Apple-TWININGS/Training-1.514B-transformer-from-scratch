# -*- coding: utf-8 -*-
"""随机抽题、随机挑臂，和我们的 XL 模型聊一轮，边聊边推到「对话墙」。

为什么用随机而不是按维度刷：按维度刷出来的都是"我知道它不会"的题；
随机抽才可能撞到**有意思的句子**（说歪了的、突然说对的、串味的）。
有意思的会打上 `note`，墙上一眼能看见。

用法：
    python ops/_wall_probe.py --rounds 12 [--arms xlv16,xlv17,xlSFv3ctl] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import urllib.request

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
sys.path.insert(0, str(G))

WALL = "http://127.0.0.1:8765/wall/say"


def say(**kw) -> None:
    body = json.dumps(kw, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(WALL, data=body,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:                                 # noqa: BLE001
        print(f"  （推送到墙失败：{type(e).__name__}）")


def note_of(ans: str, ok: bool, q: str) -> str:
    """给"有意思"的句子打标：短而准 / 明显串味 / 突然开窍。"""
    a = (ans or "").strip()
    if not a:
        return ""
    if ok and len(a) <= 12:
        return "短而准"
    if ok and ("。" not in a and "，" not in a):
        return "一句到底"
    if any(w in a for w in ("火锅", "毛肚", "老姚", "陈深", "火锅店")):
        return "人设串味"
    if any(w in a for w in ("不知道", "答不了", "不确定")):
        return "难得诚实"
    if len(a) >= 40 and ok:
        return "这条它认真了"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--arms", default="xlv16,xlv17,xlSFv3ctl,xlv11")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                           # noqa: BLE001
            pass

    import webchat  # noqa: PLC0415
    from research.bench_judge import judge_item  # noqa: PLC0415
    from research.reply_quality import is_gibberish  # noqa: PLC0415

    pools = []
    for f in ("bench200.json", "bench_extra.json", "bench_extra2.json"):
        p = R / "docs" / "bench" / f
        if p.exists():
            pools += json.loads(p.read_text(encoding="utf-8"))
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]

    say(type="sys", text=f"开始随机测试：{a.rounds} 轮 · 臂 {', '.join(arms)} · 题库 {len(pools)} 道")
    for k in range(1, a.rounds + 1):
        it = rng.choice(pools)
        arm = rng.choice(arms)
        prompt = "问：" + it["q"] + "\n答："
        cap = int(it.get("max_tok") or 128)
        try:
            with webchat._LOCK:
                model, bundle, eos_id = webchat._load(arm)
                evs = list(webchat._gen_events(model, bundle, prompt, cap, 3, temp=0.0, seed=1,
                                               eos_id=eos_id, rep_penalty=1.0, stream=False))
                done = next((p for kind, p in evs if kind == "done"), ("", {}))
                text = done[0]
        except Exception as e:                             # noqa: BLE001
            say(type="sys", text=f"{arm} 载入/生成失败：{type(e).__name__}")
            continue
        if is_gibberish(text)[0]:
            print(f"[{k}/{a.rounds}] {arm} #{it['id']} （胡言乱语，已略）", flush=True)
            continue
        v = judge_item(it, text, "eos")
        note = note_of(text, v["ok"], it["q"])
        say(arm=arm, q=it["q"], a=text.strip() or "（空）", ok=v["ok"],
            why=(v["why"] or "")[:40], note=note, dim=it["dim"], qid=it["id"])
        tag = "PASS" if v["ok"] else "fail"
        print(f"[{k}/{a.rounds}] {arm} #{it['id']} [{it['dim']}] {tag} "
              f"{(text.strip() or '(empty)')[:60]}", flush=True)
    say(type="sys", text=f"这一轮结束（{a.rounds} 轮）· 继续刷就再来一次")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
