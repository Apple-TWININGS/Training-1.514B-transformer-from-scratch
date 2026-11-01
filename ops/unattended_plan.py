# -*- coding: utf-8 -*-
"""无人值守计划：
    A. 等 `N336S.pt` 传到老盒子（8 流续传，分片已在盘上）
    B. 依次重训 N336S2 / S3 / S4 / S8（每轮 训练→评测→**自动拉权重**）
    C. M500L 那批由 `pull_when_ready.py` 并行拉，互不影响

每条都写进 `docs/无人值守-日志.md`，跑完打印「本机权重清单」。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
SSH_CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
LOG = R / "docs" / "无人值守-日志.md"
ROUNDS = [("N336S2", "n336_s2.json", 1200, "1e-5"),
          ("N336S3", "n336_s3.json", 1000, "8e-6"),
          ("N336S4", "n336_s4.json", 1000, "8e-6"),
          ("N336S8", "n336_s8.json", 800, "8e-6")]


def log(msg: str) -> None:
    line = f"- {time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    if not LOG.is_file():
        LOG.write_text("# 无人值守日志\n\n", encoding="utf-8")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ssh(script: str) -> str:
    p = subprocess.run([sys.executable, str(SSH), "--env", "gpu.env.oldbox", script],
                       cwd=str(SSH_CWD), capture_output=True, text=True)
    return (p.stdout or "") + (p.stderr or "")


def wait_for_upload(timeout_min: int = 150) -> bool:
    size = (R / "checkpoints/n336/N336S.pt").stat().st_size
    t0 = time.time()
    while time.time() - t0 < timeout_min * 60:
        out = ssh("stat -c%s /root/autodl-tmp/n336/N336S.pt 2>/dev/null")
        try:
            n = int(out.strip().splitlines()[0])
        except Exception:                       # noqa: BLE001
            n = 0
        if n == size:
            log(f"N336S.pt 已就位（{n/1e9:.2f} GB）")
            return True
        log(f"等上传：远端 {n/1e9:.2f} / {size/1e9:.2f} GB")
        time.sleep(180)
    log("✗ 上传超时")
    return False


def main() -> int:
    log("无人值守计划启动")
    if not wait_for_upload():
        return 1
    for tag, mix, steps, lr in ROUNDS:
        log(f"开始重训 {tag}（{steps} 步 · lr {lr}）")
        subprocess.run([sys.executable, str(R / "ops" / "round_runner.py"),
                        "--tag", tag, "--init", "N336S.pt", "--mix", mix,
                        "--steps", str(steps), "--lr", lr], cwd=str(R))
        local = R / "checkpoints/n336" / f"{tag}.pt"
        log(f"{tag} 完成 · 本地{'有' if local.is_file() else '**没有**'}权重")
    log("全部完成；本机权重：")
    for d in (R / "checkpoints/n336", R / "checkpoints/m500l"):
        for f in sorted(d.glob("*.pt")):
            log(f"  {f.relative_to(R)} · {f.stat().st_size/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
