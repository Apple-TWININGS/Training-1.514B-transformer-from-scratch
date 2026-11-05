# -*- coding: utf-8 -*-
"""验证磁盘守卫：两条路径都必须在余量不足时拒绝动手，且不留 .tmp。

在 002 上跑（脚本里写死了 /root 下的部署路径）：

    py D:\\_work\\rssh.py 002 --put ops/train/_test_archiver_guard.py /root/_test_guard.py
    py D:\\_work\\rssh.py 002 "/root/miniconda3/bin/python /root/_test_guard.py"

不落盘、不碰显存：第 3 项用假 free=1MB 走拒绝分支，不会真的写出文件。
"""
import importlib.util
import sys
import types

SIZE = 18163940451  # 当前 latest.pt 实测字节数


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


print("=== 1. 阈值要不要写的字节数 ===")
A = load("A", "/root/_archiver_once.py")
print("full_need(18.16G) = %.2f GB" % (A.full_need(SIZE) / 1e9))
print("lite_need(18.16G) = %.2f GB" % (A.lite_need(SIZE) / 1e9))

print("\n=== 2. 余量判定 ===")
cases = [
    ("full, free=187G", A.full_need(SIZE), 187e9, True),
    ("full, free=30G ", A.full_need(SIZE), 30e9, False),
    ("lite, free=187G", A.lite_need(SIZE), 187e9, True),
    ("lite, free=10G ", A.lite_need(SIZE), 10e9, False),
]
ok = True
for name, need, free, want in cases:
    got = A.has_room(need, free)
    ok &= (got == want)
    print("  %s -> %-5s (期望 %-5s) %s" % (name, got, want, "OK" if got == want else "FAIL"))

print("\n=== 3. _extract_model 在余量不足时是否拒绝 ===")
em = load("em", "/root/_extract_model.py")
em.shutil = types.SimpleNamespace(disk_usage=lambda p: types.SimpleNamespace(free=1_000_000))
sys.argv = ["_extract_model.py", "/root/autodl-tmp/ckpt_31b_v2/latest.pt",
            "/root/autodl-tmp/ckpt_31b_v2/archive/_guardtest.pt"]
rc = em.main()
print("  returncode =", rc, "(期望 3)")
ok &= (rc == 3)

import pathlib
leftover = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/archive/_guardtest.tmp").exists()
print("  残留 .tmp =", leftover, "(期望 False)")
ok &= (not leftover)

print("\n=== 结果 ===")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
