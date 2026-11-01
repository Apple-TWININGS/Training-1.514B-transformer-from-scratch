# -*- coding: utf-8 -*-
"""把训练日志拉到本机（仓库内），可反复跑。

为什么放仓库里：日志是**唯一能重建曲线的原始数据**，而盒子的数据盘会随实例一起消失。
之前 500M 的两条腿、N336 的日志都只在盒子上；这个脚本把它们落到
`docs/gpu-training/logs/`，顺手打印"每份日志的最后一步 / loss / val"，一眼就能看出拉回来的是不是最新的。

用法：
    python ops/fetch_logs.py                 # 拉全部
    python ops/fetch_logs.py --only M500     # 只拉一条腿
    python ops/fetch_logs.py --dry           # 只报远端大小，不下载

⚠️ 只读：通过 `_dsh_gpu/ssh_run.py` 的 `get`，不写盒子、不碰训练。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SSH = ROOT.parent / "_dsh_gpu" / "ssh_run.py"
ENV_A = str(ROOT.parent / "_dsh_gpu" / "gpu.env.nma1b")
ENV_B = str(ROOT.parent / "_dsh_gpu" / "gpu.env.oldbox")
DEST = ROOT / "docs" / "gpu-training" / "logs"

#: (腿名, env, 远端目录, 文件名列表)
TARGETS = [
    ("M500", ENV_A, "/root/autodl-tmp/pretrain500",
     ["M500.jsonl", "M500.best.json", "M500.done.json"]),
    ("M500L", ENV_A, "/root/autodl-tmp/pretrain500",
     ["M500L.jsonl", "M500L.best.json", "M500L.done.json"]),
    ("N336", ENV_B, "/root/autodl-tmp/n336",
     ["N336.jsonl", "N336.best.json", "N336.done.json"]),
]


def get(env: str, remote: str, local: pathlib.Path) -> bool:
    """下载到 `.part` 再原子替换 —— **失败不许毁掉旧副本**。

    第一版写的是「先 `unlink` 本地再 `get`」，理由是旧版 `get` 失败会留下 0 字节假文件。
    但那等于"为了防假文件，先删掉真文件"：一次网络抖动就把 `M500L.jsonl` 的 1.2 MB 历史清成了 0 字节
    （2026-10-19 11:43 真发生过）。正确做法是下到临时文件、校验非空、再 `os.replace`。
    """
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".part")
    tmp.unlink(missing_ok=True)
    out = subprocess.run([sys.executable, str(SSH), "--env", env, "get", remote, str(tmp)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = out.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0
    if ok:
        os.replace(tmp, local)
        return True
    tmp.unlink(missing_ok=True)
    return False


def summarize(p: pathlib.Path) -> str:
    name, text = p.name, ""
    try:
        if p.suffix == ".jsonl":
            lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
            last = json.loads(lines[-1])
            vals = [json.loads(x) for x in lines if '"val_mean"' in x]
            text = (f"{len(lines)} 行 · 末行 step {last.get('step', '?'):,} · "
                    f"loss {last.get('loss', float('nan')):.4f}")
            if vals:
                text += f" · 最近 val {vals[-1]['val_mean']:.4f}（{len(vals)} 次验证）"
        elif p.name.endswith(".best.json") or p.name.endswith(".done.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            text = ", ".join(f"{k}={v}" for k, v in list(d.items())[:4])
    except (json.JSONDecodeError, KeyError, ValueError):
        text = "（读不出来，可能还没生成完）"
    return f"{name}: {p.stat().st_size/1024:.0f} KB · {text}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(DEST))
    ap.add_argument("--only", default="")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    dest = pathlib.Path(a.dest)

    got = 0
    for arm, env, remote_dir, files in TARGETS:
        if a.only and a.only != arm:
            continue
        print(f"[{arm}]")
        for fn in files:
            remote = f"{remote_dir}/{fn}"
            local = dest / arm / fn
            if a.dry:
                print(f"  （dry）会拉 {remote}")
                continue
            if get(env, remote, local):
                got += 1
                print("  ✓ " + summarize(local))
            else:
                print(f"  · 跳过 {fn}（远端还没有：训练完才会出现 .done.json）")
    if not a.dry:
        print(f"\n拉回 {got} 个文件 → {dest}")
        print("  说明：`.jsonl` 是每 20 步一行的原始指标；`.best.json` 是目前最好的验证点；"
              "`.done.json` 只有跑完才有。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
