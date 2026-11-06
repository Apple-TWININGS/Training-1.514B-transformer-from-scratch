# -*- coding: utf-8 -*-
"""93% stable watcher：读 log.jsonl 的 step，到 1,173,096 就把 latest.pt 原子复制成 stable。

独立进程，不依赖 _relaunch.sh。每 300 秒查一次，每轮打一行心跳便于确认活着。
"""
import json
import pathlib
import shutil
import time

OUT = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2")
STABLE_STEP = 1_173_096
TGT = OUT / "ckpt_stable_31B_v2.pt"
TMP = OUT / "ckpt_stable_31B_v2.pt.tmp"
LOGJ = OUT / "log.jsonl"


def cur_step() -> int:
    try:
        ls = [x for x in LOGJ.read_text(encoding="utf-8").strip().splitlines() if x.strip()]
        return int(json.loads(ls[-1])["step"]) if ls else 0
    except Exception:
        return 0


print("%s watcher 启动 · 目标 step %d · 日志 %s"
      % (time.strftime("%F %T"), STABLE_STEP, LOGJ), flush=True)
while True:
    st = cur_step()
    if st >= STABLE_STEP and not TGT.exists():
        shutil.copyfile(OUT / "latest.pt", TMP)
        TMP.replace(TGT)
        print("%s ★ stable 已存 %d B" % (time.strftime("%F %T"), TGT.stat().st_size),
              flush=True)
    else:
        print("%s 心跳 step=%d%s" % (time.strftime("%F %T"), st,
                                    "（stable 已存在）" if TGT.exists() else ""),
              flush=True)
    time.sleep(300)
