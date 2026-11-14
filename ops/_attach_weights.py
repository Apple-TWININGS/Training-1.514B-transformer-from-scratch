# -*- coding: utf-8 -*-
"""盘插回来后，把老的 250M / 336M 臂目录自动登记进 webchat（2026-11-14 19:00）

用法：
    python ops/_attach_weights.py            # 只扫描并报告
    python ops/_attach_weights.py --apply    # 扫描 + 写进 webchat.py 的 ARCHIVE_ROOTS
"""
from __future__ import annotations

import argparse
import collections
import os
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parent.parent
WEBCHAT = REPO / "ops" / "chat" / "webchat.py"
DRIVES = ["E:\\", "F:\\", "G:\\", "D:\\", "C:\\"]
PATS = ("sft250m-", "sftxl-", "n336_", "xl336m-", "m500l_", "m500l")
SKIP = {"windows", "program files", "program files (x86)", "miniconda3",
        ".pnpm-store", "$recycle.bin", "system volume information", "node_modules"}


def scan() -> dict[str, int]:
    found: collections.Counter = collections.Counter()
    for dv in DRIVES:
        if not os.path.isdir(dv):
            print(f"  跳过 {dv}（不存在）")
            continue
        for dirpath, dirnames, filenames in os.walk(dv):
            dirnames[:] = [d for d in dirnames if d.lower() not in SKIP]
            for f in filenames:
                if f.lower().endswith(".pt") and f.lower().startswith(PATS):
                    found[dirpath] += 1
    return dict(found)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    print("扫描中（可能几分钟）…")
    dirs = scan()
    if not dirs:
        print("没找到老的臂权重（盘没插？）")
        return 1
    print(f"\n找到 {sum(dirs.values())} 个 .pt，分布在 {len(dirs)} 个目录：")
    for d, n in sorted(dirs.items(), key=lambda kv: -kv[1]):
        print(f"  {n:>4} 个 · {d}")

    if not a.apply:
        print("\n（只报告。加 --apply 写进 webchat.py 的 ARCHIVE_ROOTS）")
        return 0

    s = WEBCHAT.read_text(encoding="utf-8")
    if "#: AUTO-ATTACH" in s:
        s = re.sub(r"\n#: AUTO-ATTACH.*?\n(?=\n|if __name__)", "\n", s, flags=re.S)
    block = ["\n#: AUTO-ATTACH：由 ops/_attach_weights.py 生成，别手改",
             "_EXTRA_ROOTS = ["]
    for d in sorted(dirs):
        block.append(f'    pathlib.Path(r"{d}"),')
    block.append("]")
    block.append("for _r in _EXTRA_ROOTS:")
    block.append("    if _r.is_dir() and _r not in ARCHIVE_ROOTS:")
    block.append("        ARCHIVE_ROOTS.insert(0, _r)")
    block.append("")
    anchor = 'if __name__ == "__main__":'
    if anchor not in s:
        raise SystemExit("webchat.py 里找不到 __main__")
    s = s.replace(anchor, "\n".join(block) + "\n" + anchor, 1)
    WEBCHAT.write_text(s, encoding="utf-8")
    print(f"\n已写入 {WEBCHAT.name}（{len(dirs)} 个目录）· 重启 8766 生效")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
