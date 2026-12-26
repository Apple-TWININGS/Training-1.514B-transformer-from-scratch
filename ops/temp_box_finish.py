# -*- coding: utf-8 -*-
"""临时盒子收尾闭环：**拉结果 → 关机**（现在被四道闸锁住，默认关不掉任何东西）。

用户的要求：「万一守卫错了就糟了」——所以这里不是"默认允许 + 一些检查"，而是
**默认什么都不允许**，必须同时满足四条才可能真的关机：

    ① `ops/box_registry.json` 里该盒子 `role == "temp"` 且 `shutdown_allowed == true`；
    ② `never_shutdown` 为假（训练机 `gpu.env.nma1b` 明确为真，硬拒绝，**没有 --force 逃生口**）；
    ③ 环境变量 `DSH_ALLOW_SHUTDOWN=1`（显式打开闸门，平时不设）；
    ④ **现场检查**：盒子上不能有训练/评测进程、GPU 利用率必须为 0（任何一条不满足就拒绝）。

用法：
    python ops/temp_box_finish.py --env gpu.env.new1 --pull <HOME>/out.json:docs/bench/out.json
    python ops/temp_box_finish.py --env gpu.env.nma1b          # 一定被拒
    python ops/temp_box_finish.py --env gpu.env.new1 --dry-run # 只看会不会被拒

注意：`--force` 已被移除。要关训练机，只能去 AutoDL 控制台手动操作。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
REG = ROOT / "ops" / "box_registry.json"
SSH_RUN = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
SSH_CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
LEDGER = ROOT / "docs" / "gpu-training" / "临时盒子台账.md"
GATE_ENV = "DSH_ALLOW_SHUTDOWN"
BUSY_PATTERNS = ("pretrain500", "sft_modern", "posttrain", "_bench_pt_run", "_tokenize_append")


def ssh(env: str, script: str) -> str:
    p = subprocess.run([sys.executable, str(SSH_RUN), "--env", env, script],
                       cwd=str(SSH_CWD), capture_output=True, text=True)
    return (p.stdout or "") + (p.stderr or "")


def live_busy(env: str) -> tuple[bool, str]:
    """现场检查：有训练/评测进程，或 GPU 利用率非 0 → 视为忙。"""
    out = ssh(env, "ps -eo args | grep -E '" + "|".join(BUSY_PATTERNS) + "' | grep -v grep | head -3; "
                   "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null")
    busy_proc = [ln for ln in out.splitlines() if any(p in ln for p in BUSY_PATTERNS)]
    gpu_nums = [int(x.strip().rstrip("%")) for x in out.splitlines()
                if x.strip().rstrip("%").isdigit()]
    if busy_proc:
        return True, "有任务进程：" + busy_proc[0][:80]
    if any(g > 0 for g in gpu_nums):
        return True, f"GPU 利用率非 0：{gpu_nums}"
    return False, "空闲"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--pull", action="append", default=[], help="远端:本地（可多次）")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    reg = json.loads(REG.read_text(encoding="utf-8"))
    box = reg["boxes"].get(a.env)
    if box is None:
        print(f"✗ 注册表里没有 {a.env}：拒绝任何操作")
        return 2

    print(f"盒子 {a.env}：role={box['role']} · {box['what']}")
    if box.get("never_shutdown"):
        print("✗ 硬拒绝：这台被标了 never_shutdown（训练/主实验机），代码层面没有逃生口。")
        print("  确需关机请去 AutoDL 控制台手动操作。")
        return 3
    if box["role"] != "temp" or not box.get("shutdown_allowed"):
        print("✗ 拒绝：只有 role=temp 且 shutdown_allowed=true 的盒子允许自动关机。")
        return 3
    if os.environ.get(GATE_ENV) != "1":
        print(f"✗ 拒绝：闸门未打开（需要显式设置 {GATE_ENV}=1）。")
        print("  这是三层保险的第二层：平时谁都不设，就不会误关。")
        return 3

    for spec in a.pull:
        remote, local = spec.split(":", 1)
        r = subprocess.run([sys.executable, str(SSH_RUN), "--env", a.env, "get", remote, local],
                           cwd=str(SSH_CWD))
        if r.returncode != 0:
            print(f"✗ 拉取失败：{remote} → 不关机")
            return 4
        print(f"✓ 已拉回 {remote} → {local}")

    busy, why = live_busy(a.env)
    print(f"现场检查：{why}")
    if busy:
        print("✗ 拒绝：盒子上还有任务/GPU 在跑。")
        return 3
    if a.dry_run:
        print("dry-run：四道闸都通过，真实执行时才会关机")
        return 0

    print("四道闸全部通过，正在关机…")
    ssh(a.env, "nohup shutdown -h now >/dev/null 2>&1 &")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    if not LEDGER.is_file():
        LEDGER.write_text("# 临时盒子台账\n\n| 时间 | 盒子 | 干了什么 | 结果 |\n|---|---|---|---|\n",
                          encoding="utf-8")
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(f"| {time.strftime('%F %T')} | {a.env}（temp） | 拉回 {len(a.pull)} 个文件后关机 | 完成 |\n")
    print("已下发关机")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
