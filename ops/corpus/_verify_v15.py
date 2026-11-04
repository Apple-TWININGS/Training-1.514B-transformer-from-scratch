# -*- coding: utf-8 -*-
"""corpus-v15 验收：软链数 / 逐 profile 对账 / 总数对账 / EOS 抽检（全量 shard）

用法：/root/miniconda3/bin/python /root/autodl-tmp/_verify_v15.py
b1b 只有 2 GiB 内存 + 0.5 核 ⇒ 一律分块，不 memmap、不 np.asarray(int64)。
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
OUT = T / "corpus-v15"
CH = 64 * 1024 * 1024  # 64 MB = 32M token


def count_eos_and_last(path: pathlib.Path):
    n = path.stat().st_size // 2
    eos = 0
    last = None
    with open(path, "rb") as f:
        while True:
            buf = f.read(CH)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            eos += int(np.count_nonzero(a == 1))
            last = int(a[-1])
    return n, eos, last


def main() -> int:
    m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    prof = m["profiles"]
    print(f"manifest: {len(prof)} profile · {m['total_train_tokens']:,} token")

    # ① 软链
    sl = []
    for root, dirs, files in os.walk(OUT):
        for f in files:
            p = pathlib.Path(root) / f
            if p.is_symlink():
                sl.append(str(p))
    print(f"① 软链: {len(sl)} {'✅' if not sl else '❌ ' + str(sl[:3])}")

    # ② 逐 profile 实字节 vs 记账
    bad, zero, tot_actual, files_n = 0, 0, 0, 0
    for name, info in prof.items():
        d = OUT / name
        bins = list(d.glob("*.bin")) if d.is_dir() else []
        files_n += len(bins)
        act = sum(p.stat().st_size for p in bins) // 2
        tot_actual += act
        if act == 0:
            zero += 1
            print(f"  ❌ {name}: 空")
        elif act != info["train_tokens"]:
            bad += 1
            print(f"  ❌ {name}: 记 {info['train_tokens']:,} 实 {act:,}")
    print(f"② 记账 {m['total_train_tokens']:,} · 实际 {tot_actual:,} · "
          f"{'✅' if tot_actual == m['total_train_tokens'] else '❌ 差 %d' % (m['total_train_tokens']-tot_actual)}")
    print(f"   空 profile {zero} · 账不符 {bad} · bin 文件 {files_n}")

    # ③ 新 profile 的 EOS：skypile 应 == 9,848,095；public_domain 应 == 2,381
    print("③ EOS 全量扫描（skypile 5 片 + public_domain）")
    total_eos = 0
    for f in ["train-00004.bin", "train-00005.bin", "train-00006.bin",
              "train-00007.bin", "train-00008.bin"]:
        n, eos, last = count_eos_and_last(OUT / "skypile_019" / f)
        total_eos += eos
        print(f"   {f}: {n:,} token · EOS {eos:,} · last={last}")
    print(f"   skypile EOS 合计 {total_eos:,}（源 docs 9,848,095）"
          f" {'✅' if total_eos == 9_848_095 else '❌ 差 %d' % (total_eos - 9_848_095)}")
    n, eos, last = count_eos_and_last(OUT / "public_domain" / "public_domain.bin")
    print(f"   public_domain: {n:,} token · EOS {eos:,} · last={last}")

    ok = (not sl) and bad == 0 and zero == 0 and tot_actual == m["total_train_tokens"] \
        and total_eos == 9_848_095
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
