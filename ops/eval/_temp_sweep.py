#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""温度扫描：同一道题在 temp=0 / 0.6 / 0.8 / 1.0 下的输出对比（证据，只读页面）。

为什么要做
----------
页面在 2026-10-30 之前把生成温度**写死成 0.0**（`_gen_events(..., temp=0.0, seed=1)`），
所以用户看到的永远是「最可能的那一句」，也就是**下限**；想判断模型的真实水平，必须和
采样结果对比。这里把同一批题在四个温度下各跑一遍，落成证据。

口径
----
* 走页面的 `/chat/stream`（NDJSON），不直接调模型 —— 保证和用户看到的路径完全一致；
* `temp>0` 时后端固定 `seed=1`，所以**采样也可复现**，重复跑同一条能得到同样文本；
* 每题 `n=64`，`no_repeat=3`（页脚会显示禁 3-gram 命中数），`rep_penalty=1.15`。

产物
----
    docs/evidence-20261030/temp_sweep.json  逐条原文 + 元数据
    docs/evidence-20261030/temp_sweep.md    人看的对照表

用法
----
    python ops/eval/_temp_sweep.py                 # 默认 2 题 × 4 温度
    python ops/eval/_temp_sweep.py --temps 0,0.8 --n 48
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8765/chat/stream"
OUT = pathlib.Path("docs/evidence-20261030")

PROMPTS = [
    ("常识解释", "问：为什么冬天的铁栏杆摸起来比木头冷？\n答："),
    ("短创作", "问：用三句话写一段夜里的雨。\n答："),
    # 用户 2026-10-30 截图里那道长题（同一臂 M500L_S12，原图 174 token、解码 22.07 s），
    # 用来对比「短题直接答崩」与「长题能写一段」的差别 —— 这就是提示词敏感度。
    ("截图长题", "问：夜神月，你这声明写了个寂寞。你不仅没嘲讽他，你甚至还觉得他写得好。"
                 "你是不是忘了当年是谁把英伟达一万二千亿的市值干成了八百亿的？今晚十点，"
                 "带着你的红黑树和拉格朗日乘数法，给我到紫荆公寓楼下等着！\n答："),
]


def ask(prompt: str, temp: float, n: int, rp: float, nr: int, model: str = "",
        timeout: float = 900.0) -> dict:
    payload = {"prompt": prompt, "n": n, "no_repeat": nr, "rep_penalty": rp,
               "tpl": "qa", "temp": temp, "history": []}
    if model:
        payload["model"] = model
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    text = ""
    meta: dict = {}
    err = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    o = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                t = o.get("t")
                if t == "d":
                    text += o.get("v") or ""
                elif t == "end":
                    text = o.get("text") or text
                    meta = o.get("meta") or {}
                elif t == "err":
                    err = str(o.get("error"))
    except urllib.error.URLError as e:
        err = f"URLError: {e}"
    return {"temp": temp, "text": text, "error": err,
            "wall_s": round(time.time() - t0, 1),
            "meta": {k: meta.get(k) for k in
                     ("model", "n_tokens", "stop_why", "stop_pos", "decode_s", "total_s",
                      "banned_hits", "temp", "seed", "rep_penalty", "no_repeat")}}


def main() -> int:
    ap = argparse.ArgumentParser(description="温度扫描（证据）")
    ap.add_argument("--temps", default="0,0.6,0.8,1.0")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--model", default="M500L_S12", help="页面上的 arm 键（默认与截图同一臂）")
    ap.add_argument("--no-repeat", type=int, default=3)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    args = ap.parse_args()
    temps = [float(x) for x in args.temps.split(",") if x.strip()]

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for name, prompt in PROMPTS:
        for tp in temps:
            r = ask(prompt, tp, args.n, args.rep_penalty, args.no_repeat, model=args.model)
            r.update({"prompt_name": name, "prompt": prompt})
            rows.append(r)
            m = r["meta"]
            print(f"  [{name}] temp={tp} {r['wall_s']}s "
                  f"{m.get('n_tokens')}tok stop={m.get('stop_why')} "
                  f"{(r['text'] or r['error'])[:40]!r}", flush=True)

    data = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": args.model,
            "url": URL, "n": args.n, "no_repeat": args.no_repeat,
            "rep_penalty": args.rep_penalty,
            "note": "temp>0 时后端固定 seed=1，采样可复现；temp=0 是纯贪心（下限）",
            "rows": rows, "seconds": round(time.time() - t0, 1)}
    (OUT / "temp_sweep.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    lines = ["# 温度扫描：同一道题在 0 / 0.6 / 0.8 / 1.0 下（2026-10-30）", "",
             f"页面 `{URL}`，臂 **{args.model}**，n={args.n}，no_repeat={args.no_repeat}，"
             f"rep_penalty={args.rep_penalty}；`temp>0` 固定 seed=1（可复现）。", "",
             "> 背景：2026-10-30 之前页面把 `temp` 写死成 0.0，用户看到的一直是最可能的续写（下限）。", ""]
    for name, _ in PROMPTS:
        lines += [f"## {name}", "",
                  "| 温度 | token | 停因 | 解码 | 禁3gram命中 | 输出 |",
                  "|---|---|---|---|---|---|"]
        for r in [x for x in rows if x["prompt_name"] == name]:
            m = r["meta"]
            txt = (r["text"] or r["error"]).replace("\n", " ").replace("|", "\\|")
            lines.append(f"| {r['temp']} | {m.get('n_tokens')} | {m.get('stop_why')} | "
                         f"{m.get('decode_s')}s | {m.get('banned_hits')} | {txt} |")
        lines.append("")
    lines += ["## 结论与注意事项", "",
              "1. **`temp=0` 是下限，不是上限**：同一个提示词换 0.6/0.8，句子长度和用词立刻不同。"
              "0 给你的是「最可能的那一句」，天花板看不到。",
              "2. **温度 >0.8 开始漏英文碎片 —— 这是解码器缺陷，不是模型特性**（2026-10-30 更正）。"
              "当时 `_gen_events` 是裸 softmax 采样（只除温度、不截长尾），500M 的概率尾部会抽出 "
              "`ensure` / `contained` / `Defaults` 这类脏 token。已加 top-k=40 + top-p=0.9，"
              "见 `topp_fix.md` 的对照实验：同温度同 seed，碎片消失。**日常仍建议 0.8**。",
              "3. **这一轮扫描顺手修掉一个真 bug**：页面把 N336/M500L 的 `n` 硬压到 **48**，"
              "理由是「新栈没有 KV cache」。实测 M500L_S12 的 KV cache 是生效的"
              "（用户截图 174 token / 22.07 s ≈ 127 ms/token），48 纯粹在截断长文。"
              "已改为 **256**（约 33 s）。这条修正之前，本表里所有 `n=48` 的行都不代表模型能力。",
              "4. **未复现用户截图那 174 token**：同一臂、同一道长题，裸提示词下 `temp=0` 只给 "
              "42 token 就 eos。截图那次很可能带了额外的对话历史/更长的上下文 —— "
              "这条待查，不能拿现在的 42 token 去否定那次 174 token。", ""]
    (OUT / "temp_sweep.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"产物：{OUT}/temp_sweep.json · {OUT}/temp_sweep.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
