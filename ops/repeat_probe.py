# -*- coding: utf-8 -*-
"""复读体检：**这是预训练带来的，还是 SFT 造成的？**

做法：同一批 probe、同样贪心解码、**关掉 n-gram 硬禁**（否则测的是我们没有的东西），
对每个 checkpoint 量三个数：
    · 重复率  = 1 − 不同 4-gram / 总 4-gram     （越高越过措辞
    · 最长复读：最短的"内容重复"窗口（8/12/16 字里最早炸的那个）
    · 平均长度

对比组：
    M500L.latest      ← **纯预训练底座**（SFT 之前）
    M500L_S           ← 第一轮 SFT（lesson9_safe）
    M500L_S10 / S11   ← 后来的轮次（考试向）
这样就能分清"底座本来就会复读" vs "SFT 把分布压塌了"。

用法（GPU 机）：
    python ops/repeat_probe.py --ckpts M500L.latest M500L_S M500L_S10 M500L_S11 --n 96
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

PROBES = [
    ("闲聊", "你好，今天过得怎么样？"),
    ("长写", "写一段 150 字的日记，讲讲今天下雨。"),
    ("解释", "解释一下为什么冬天屋里会干燥，说 100 字。"),
    ("算术", "一个书架有 3 层，每层放 12 本书。借出 15 本后，又买来 8 本。现在书架上有多少本书？"),
    ("逻辑", "小明比小红高，小红比小刚高。三人中谁最矮？"),
]

CKPT_DIR = pathlib.Path("/root/autodl-tmp/pretrain500")


def load(name: str):
    """统一加载器（底座没有 meta 时会借用同目录 SFT 权重的 arch_cfg）。"""
    from ops.ckpt_load import load_any
    return load_any(CKPT_DIR / f"{name}.pt")[:2]


def gen(model, bundle, prompt: str, n: int, device: str) -> tuple[str, str]:
    import torch
    ids = bundle.encode(prompt)
    start, stop = len(ids), "cap"
    with torch.no_grad():
        for _ in range(n):
            out = model(torch.tensor([ids], device=device))
            out = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            nxt = int(out.argmax(-1))
            if nxt == bundle.eos_id:
                stop = "eos"
                break
            ids.append(nxt)
    return bundle.decode(ids[start:]), stop


def repeat_metrics(text: str) -> tuple[float, int]:
    """返回 (4-gram 重复率, 最短炸掉的窗口长度)。"""
    t = "".join(text.split())
    if len(t) < 8:
        return 0.0, 0
    grams = [t[i:i + 4] for i in range(len(t) - 3)]
    rep = 1 - len(set(grams)) / max(1, len(grams))
    win = 0
    for k in (8, 12, 16, 24):
        if len(t) < k * 2:
            continue
        seen = collections.Counter(t[i:i + k] for i in range(len(t) - k + 1))
        if seen.most_common(1)[0][1] >= 3:      # 同一段出现 3 次以上 = 复读
            win = k
            break
    return round(rep, 3), win


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    rows = []
    for name in a.ckpts:
        model, bundle = load(name)
        model.to(a.device)
        print(f"\n== {name} ==")
        for tag, q in PROBES:
            prompt = f"问：{q}\n答："
            text, stop = gen(model, bundle, prompt, a.n, a.device)
            rep, win = repeat_metrics(text)
            rows.append({"ckpt": name, "probe": tag, "len": len(text), "stop": stop,
                         "rep": rep, "win": win, "text": text[:200]})
            print(f"  {tag:<6} len={len(text):>3} {stop:<4} 重复率={rep:.2f} "
                  f"{'复读窗口 '+str(win)+' 字' if win else ''}  | {text[:60]!r}")

    out = pathlib.Path("/root/autodl-tmp/_lesson9/repeat_probe.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n-> " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
