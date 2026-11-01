# -*- coding: utf-8 -*-
"""盯梢：每 10 分钟抓一次两台机器的状态，追加到 `docs/无人值守-日志.md`。

为什么要有它：用户明确说"盯紧点，别忘任务"。光靠"我记得"是不可靠的 ——
2026-10-21 早上就是因为**没有回头核实任务真的在跑**，老盒子空转了一夜。
所以把"看状态"变成一条**有日志、可回溯**的自动动作。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
LOG = R / "docs" / "无人值守-日志.md"

CHECK = r"""
set +e
echo "-- GPU"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "-- 训练进程"
ps -eo etime,args | grep -E "sft_modern" | grep -v grep | sed 's/-u -m research.sft_modern//' | cut -c1-100 | head -3
echo "-- 最近日志"
for f in /root/autodl-tmp/_lesson9/b_s10.log /root/autodl-tmp/_lesson9/s10.log \
         /root/autodl-tmp/_lesson9/m500l_sym_series.log /root/autodl-tmp/n336/N336.log; do
  [ -f "$f" ] && echo "$(basename $f): $(tail -1 $f | cut -c1-100)"
done
echo "-- 权重"
ls /root/autodl-tmp/n336/*.pt 2>/dev/null | wc -l
ls /root/autodl-tmp/pretrain500/*.pt 2>/dev/null | wc -l
"""


def ssh(env: str) -> str:
    p = subprocess.run([sys.executable, str(SSH), "--env", env, CHECK],
                       cwd=str(CWD), capture_output=True, text=True)
    return (p.stdout or "").strip() or (p.stderr or "").strip()[:200]


def main() -> int:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 36      # 36 × 10 分钟 = 6 小时
    for i in range(rounds):
        stamp = time.strftime("%F %T")
        blocks = []
        for env, name in (("gpu.env.oldbox", "老盒子"), ("gpu.env.nma1b", "A 机")):
            blocks.append(f"### {name}\n```\n{ssh(env)}\n```")
        local = sorted(p.name for p in (R / "checkpoints/n336").glob("*.pt")) + \
            sorted(p.name for p in (R / "checkpoints/m500l").glob("*.pt"))
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"\n## 巡检 {stamp}\n\n" + "\n".join(blocks) +
                    f"\n**本机权重** {len(local)} 份：{', '.join(local)}\n")
        print(f"[{stamp}] 巡检已记录", flush=True)
        time.sleep(600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
