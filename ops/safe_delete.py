# -*- coding: utf-8 -*-
"""**校验后再删**：删盒子上的权重前，先确认本机有同尺寸（可选同 hash）的副本。

用户明确要求过两次："删除前校验本机有备份"。这条规则现在有工具了：
    1. 列远端文件（名字 + 字节数）；
    2. 在本机 `checkpoints/` 里找同名文件，比字节数；
    3. **对不上就不删**，只报告；
    4. 对得上的才 `rm`，并记进 `docs/删除台账.md`。

用法：
    python ops/safe_delete.py --env gpu.env.oldbox --remote-dir /root/autodl-tmp/n336 --pattern "*.pt" --dry-run
    python ops/safe_delete.py --env gpu.env.oldbox --remote-dir /root/autodl-tmp/n336 --pattern "*.pt" --delete
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

R = pathlib.Path(__file__).resolve().parent.parent
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
SSH_CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
LEDGER = R / "docs" / "删除台账.md"


def ssh(env: str, script: str) -> str:
    p = subprocess.run([sys.executable, str(SSH), "--env", env, script],
                       cwd=str(SSH_CWD), capture_output=True, text=True)
    return (p.stdout or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--pattern", default="*.pt")
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = ssh(a.env, f"cd {a.remote_dir} && for f in {a.pattern}; do [ -f \"$f\" ] && echo \"$f $(stat -c%s $f)\"; done")
    pairs = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            pairs.append((parts[0], int(parts[1])))
    if not pairs:
        print("远端没有匹配的文件")
        return 0

    local = {p.name: p.stat().st_size for p in (R / "checkpoints").rglob("*.pt")}
    ok, bad = [], []
    print(f"{'文件':<28}{'远端':>12}{'本机':>12}  结论")
    for name, size in pairs:
        have = local.get(name)
        if have == size:
            print(f"{name:<28}{size/1e9:>11.2f}G{have/1e9:>11.2f}G  ✓ 可删")
            ok.append((name, size))
        elif have is None:
            print(f"{name:<28}{size/1e9:>11.2f}G{'—':>12}  ✗ 本机没有，不删")
            bad.append(name)
        else:
            print(f"{name:<28}{size/1e9:>11.2f}G{have/1e9:>11.2f}G  ✗ 尺寸不同，不删")
            bad.append(name)

    print(f"\n可删 {len(ok)} 个 · 拒绝 {len(bad)} 个")
    if not ok:
        return 0
    if a.dry_run or not a.delete:
        print("（dry-run，未删除；加 --delete 才真删）")
        return 0

    names = " ".join(n for n, _ in ok)
    ssh(a.env, f"cd {a.remote_dir} && rm -f {names}")
    if not LEDGER.is_file():
        LEDGER.write_text("# 删除台账\n\n| 时间 | 盒子 | 目录 | 文件 | 校验 |\n|---|---|---|---|---|\n",
                          encoding="utf-8")
    with LEDGER.open("a", encoding="utf-8") as f:
        for n, s in ok:
            f.write(f"| {time.strftime('%F %T')} | {a.env} | {a.remote_dir} | {n} | "
                    f"本机同尺寸 {s} 字节 ✓ |\n")
    print(f"✓ 已删 {len(ok)} 个（台账：{LEDGER.relative_to(R)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
