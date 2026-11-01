# -*- coding: utf-8 -*-
"""无人值守：**M500L SFT 系列跑完一份就自动拉一份**，并记账。

为什么用 Python 而不是 .ps1：Windows PowerShell 读无 BOM 的 UTF-8 中文会按 GBK 解析，
脚本里的中文直接导致 ParserError（刚踩过）。Python 没这个问题。

只做三件事：
    1. 每 2 分钟看一次远端 `M500L_S*.pt`，大小 ≥ 2.0 GB 视为写完；
    2. 本地没有的就用 `par_download.py`（8 流）拉回来；
    3. 拉完把对应 `final_/bench_` 的 jsonl 也拉回，往台账追加一行。

**不会关机**：训练机上 M500 还在跑，关机等于杀主实验。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
ENV = "gpu.env.nma1b"
SSH_CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
DST = R / "checkpoints" / "m500l"
#: ⚠️ 磁盘安全线：七份 M500L（各 ~2.0 GB）就要 14 GB，再加 336M 那几份很容易把 D 盘吃掉。
#: 所以设两道硬线：**剩余空间 < 15 GB 就停拉**，**本地权重总占用 > 40 GB 也停拉**。
MIN_FREE_GB = 15.0
MAX_TOTAL_GB = 40.0


def disk_free_gb(path: pathlib.Path) -> float:
    import shutil
    return shutil.disk_usage(str(path)).free / 1e9


def local_total_gb() -> float:
    total = 0
    for d in (R / "checkpoints").rglob("*.pt"):
        total += d.stat().st_size
    return total / 1e9
LEDGER = R / "docs" / "SFT轮次台账.md"
EXPECT = 7
MIN_BYTES = 2_000_000_000


def ssh(script: str) -> str:
    p = subprocess.run([sys.executable, str(SSH), "--env", ENV, script],
                       cwd=str(SSH_CWD), capture_output=True, text=True)
    return (p.stdout or "") + (p.stderr or "")


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 8 * 3600
    pulled = set()
    while time.time() < deadline:
        out = ssh("ls -l /root/autodl-tmp/pretrain500/M500L_S*.pt 2>/dev/null")
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 9 or not parts[-1].endswith(".pt"):
                continue
            size, name = int(parts[4]), pathlib.Path(parts[-1]).name
            if size < MIN_BYTES or name in pulled:
                continue
            dst = DST / name
            if dst.is_file() and dst.stat().st_size == size:
                pulled.add(name)
                continue
            print(f"[{time.strftime('%H:%M:%S')}] 拉 {name}（{size/1e9:.2f} GB）", flush=True)
            subprocess.run([sys.executable, str(R / "ops" / "par_download.py"), "--env", ENV,
                            "--remote", f"/root/autodl-tmp/pretrain500/{name}",
                            "--local", str(dst), "--streams", "8"], cwd=str(R))
            tag = name.replace("M500L_", "").replace(".pt", "")
            for kind in ("final", "bench"):
                subprocess.run([sys.executable, str(SSH), "--env", ENV, "get",
                                f"/root/autodl-tmp/_lesson9/{kind}_M500L_{tag}.jsonl",
                                str(R / "docs" / "bench" / "n336s" / f"{kind}_M500L_{tag}.jsonl")],
                               cwd=str(SSH_CWD))
            if not LEDGER.is_file():
                LEDGER.write_text("# SFT 轮次台账\n\n| 时间 | 轮次 | 权重 | 本地备份 |\n|---|---|---|---|\n",
                                  encoding="utf-8")
            with LEDGER.open("a", encoding="utf-8") as f:
                f.write(f"| {time.strftime('%F %H:%M')} | M500L_{tag} | "
                        f"pretrain500/{name} | checkpoints/m500l/{name} ✓ |\n")
            pulled.add(name)
            print(f"  ✓ {name} 完成", flush=True)

        #: 每次轮询前先看盘：不够就停，绝不把用户硬盘撑爆
        free = disk_free_gb(R)
        used = local_total_gb()
        if free < MIN_FREE_GB or used > MAX_TOTAL_GB:
            print(f"⚠️ 停止拉取：剩余 {free:.1f} GB（线 {MIN_FREE_GB}）· "
                  f"本地权重 {used:.1f} GB（线 {MAX_TOTAL_GB}）", flush=True)
            return 0

        if len(pulled) >= EXPECT:
            print("七轮全部拉回，退出", flush=True)
            return 0
        time.sleep(120)
    print(f"超时退出（已拉 {len(pulled)} 份）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
