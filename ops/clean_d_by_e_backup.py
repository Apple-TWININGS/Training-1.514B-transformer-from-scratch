# -*- coding: utf-8 -*-
"""先把 D 盘老权重复制到 E 盘并校验，校验通过再删 D 上的那份。

每个文件：
    ① E 没有 → 复制；E 已有 → 只校验
    ② 校验：字节数相等 **且** md5 相等（大小相同也可能是巧合）
    ③ 通过 → 删 D 上的；不通过 → 保留
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import time

ROOTS = [pathlib.Path(r"D:\my_projects\_sft250m"),
         pathlib.Path(r"D:\my_projects\_refmodels")]
E_ROOT = pathlib.Path(r"E:\backup\D-cleanup-2026-10-20")
LEDGER = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\删除台账.md")


def md5(p: pathlib.Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_of(p: pathlib.Path) -> pathlib.Path:
    for root in ROOTS:
        if root in p.parents:
            return pathlib.Path(root.name) / p.relative_to(root)
    return pathlib.Path(p.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--min-gb", type=float, default=1.0)
    a = ap.parse_args()

    files = []
    for root in ROOTS:
        files += [p for p in sorted(root.rglob("*.pt")) if p.stat().st_size >= a.min_gb * 1e9]
    print(f"候选 {len(files)} 个 · 合计 {sum(p.stat().st_size for p in files)/1e9:.1f} GB")

    to_copy, to_verify, failed = [], [], []
    for p in files:
        e = E_ROOT / rel_of(p)
        if not e.is_file():
            to_copy.append((p, e))
        elif e.stat().st_size != p.stat().st_size:
            failed.append((p, "E 已有但大小不同"))
        else:
            to_verify.append((p, e))
    print(f"  需复制 {len(to_copy)}（{sum(p.stat().st_size for p,_ in to_copy)/1e9:.1f} GB）"
          f" · 已备份待校验 {len(to_verify)} · 冲突 {len(failed)}")

    if not a.apply:
        for p, e in to_copy[:6]:
            print(f"   [复制] {p.stat().st_size/1e9:.2f} GB  {p}  ->  {e}")
        for p, _ in to_verify[:6]:
            print(f"   [校验后删] {p.stat().st_size/1e9:.2f} GB  {p}")
        print("\n（干跑：加 --apply 才执行）")
        return 0

    ok = []
    for p, e in to_copy:
        if not a.copy:
            continue
        e.parent.mkdir(parents=True, exist_ok=True)
        print(f"复制 {p.name} ({p.stat().st_size/1e9:.2f} GB)", flush=True)
        shutil.copy2(p, e)
        if e.stat().st_size == p.stat().st_size:
            to_verify.append((p, e))
        else:
            failed.append((p, "复制后大小不符"))

    for p, e in to_verify:
        if e.stat().st_size != p.stat().st_size:
            failed.append((p, "校验时大小不符"))
            continue
        print(f"md5 校验 {p.name} ...", flush=True)
        if md5(p) == md5(e):
            ok.append((p, e))
        else:
            failed.append((p, "md5 不一致"))

    freed = 0
    for p, _e in ok:
        sz = p.stat().st_size
        p.unlink()
        freed += sz
    print(f"\n校验通过并删除 {len(ok)} 个 · 释放 {freed/1e9:.1f} GB · 失败 {len(failed)}")
    for p, why in failed:
        print(f"  保留 {p}（{why}）")

    if ok:
        if not LEDGER.is_file():
            LEDGER.write_text("# 删除台账\n\n| 时间 | 位置 | 文件 | 依据 |\n|---|---|---|---|\n",
                              encoding="utf-8")
        with LEDGER.open("a", encoding="utf-8") as f:
            for p, _e in ok:
                r = rel_of(p).as_posix()
                f.write(f"| {time.strftime('%F %T')} | D:\\my_projects | {r} | "
                        f"复制到 E:\\backup\\D-cleanup-2026-10-20\\{r} 后字节数+md5 双校验 |\n")
        print(f"已记账 -> {LEDGER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
