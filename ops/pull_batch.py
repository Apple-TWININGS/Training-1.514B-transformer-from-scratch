# -*- coding: utf-8 -*-
"""按优先级把 500M 的 SFT 权重一份份拉回本地，**每份拉完立刻验 zip**。

为什么写这个：`M500L_S2.pt` 就是"大小对、内容截断"的典型（`zipfile.is_zipfile` 为假），
页面会把它显示成可点，点下去 torch.load 才炸。所以拉完必须验，不验等于没拉。

用法：python ops/pull_batch.py --names M500L_S11 M500L_REPAIR ...
"""
from __future__ import annotations

import argparse
import re
import pathlib
import subprocess
import sys
import zipfile

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
ENV = "gpu.env.nma1b"
REMOTE_DIR = "/root/autodl-tmp/pretrain500"
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
SSH_CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")


def remote_size(name: str) -> int | None:
    """远端大小。⚠️ AutoDL 每次新连接会先打印欢迎横幅，直接 `int(stdout)` 会得到 None，
    于是误报"远端不存在"（第一次就是这么翻车的）。这里取输出里**最后一个纯数字**。"""
    p = subprocess.run([sys.executable, str(SSH), "--env", ENV,
                        f"stat -c%s {REMOTE_DIR}/{name}.pt 2>/dev/null"],
                       cwd=str(SSH_CWD), capture_output=True, text=True)
    nums = re.findall(r"\b(\d{6,})\b", (p.stdout or "") + (p.stderr or ""))
    return int(nums[-1]) if nums else None


def say(msg: str, **kw) -> None:
    """控制台是 GBK 时 ✓ / · 会抛 UnicodeEncodeError（跑完了也崩）⇒ 兜底成 ASCII。"""
    try:
        print(msg, flush=True, **{})
    except Exception:                                   # noqa: BLE001
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    a = ap.parse_args()
    dst = R / "checkpoints" / "m500l"
    dst.mkdir(parents=True, exist_ok=True)

    for name in a.names:
        local = dst / f"{name}.pt"
        if local.is_file() and zipfile.is_zipfile(local):
            say(f"[OK] {name} 本机已完好（{local.stat().st_size/1e9:.2f} GB），跳过", flush=True)
            continue
        if local.is_file():
            say(f"[!] {name} 本机文件损坏，先删再重拉", flush=True)
            local.unlink()
        size = remote_size(name)
        if size is None:
            say(f"[X] {name} 远端不存在，跳过", flush=True)
            continue
        say(f"[DL] {name}（{size/1e9:.2f} GB）开始", flush=True)
        subprocess.run([sys.executable, str(R / "ops" / "par_download.py"), "--env", ENV,
                        "--remote", f"{REMOTE_DIR}/{name}.pt", "--local", str(local),
                        "--streams", "8"], cwd=str(R))
        ok = local.is_file() and zipfile.is_zipfile(local) and local.stat().st_size == size
        print(f"{'✓' if ok else '✗'} {name} 完成验证：{local.stat().st_size/1e9:.2f} GB · zip={ok}", flush=True)
        if not ok and local.is_file():
            local.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
