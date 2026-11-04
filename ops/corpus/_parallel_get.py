"""**并行下载盒子上的权重到本地 E:** —— 4 连接并发拉文件，逐个校验字节数。

## 为什么需要

盒子上有 9 个 **唯一副本** 的 500M 权重（合计 17.1 GB），本地 D/E 都没有：

    M500L2_S2/S3/S4/S5/S7/S8   ← L2 实验线（6 个）
    M500L_REPAIR               ← 排行榜 #5
    M500L_S14                  ← 排行榜 #6
    M500L_S15                  ← 排行榜 #7

它们是**排行榜正在显示的臂**，不能删；但也**不该只有一份**。这个脚本只做备份，**不删除远端任何东西**。

## 为什么按文件并行（而不是切块）

9 个文件正好够 4 条连接轮流搬。切块要用远端 `split`，还得在远端拼回去 —— 
对一个「只是备份」的任务不值得。按文件并行实现简单、断了只丢一个文件。

## 断点续传

远端字节数 == 本地字节数 ⇒ 跳过。不一致就重下（不做字节级续传，
因为 paramiko 的 sftp.get 没有 offset 语义，自己做容易错位）。

用法：
    python -u _parallel_get.py                # 下全部 9 个
    python -u _parallel_get.py --env gpu.env.nma1b
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
PY = sys.executable
DST = pathlib.Path(r"E:\模型权重备份\from-box-20261022")
REMOTE = "/root/autodl-tmp/pretrain500"

FILES = [
    "M500L2_S2.pt", "M500L2_S3.pt", "M500L2_S4.pt",
    "M500L2_S5.pt", "M500L2_S7.pt", "M500L2_S8.pt",
    "M500L_REPAIR.pt", "M500L_S14.pt", "M500L_S15.pt",
]
N = 4


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ssh(env: str, cmd: str, timeout: int = 300) -> tuple[int, str]:
    r = subprocess.run([PY, "-u", str(G / "ssh_run.py"), "--env", env, cmd],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def last_int(out: str) -> int:
    for line in reversed(out.strip().splitlines()):
        if line.strip().isdigit():
            return int(line.strip())
    return 0


def one(env: str, name: str) -> tuple[str, bool, int, str]:
    dst = DST / name
    rc, out = ssh(env, f"stat -c %s {REMOTE}/{name} 2>/dev/null || echo 0", 180)
    want = last_int(out)
    if want <= 0:
        return name, False, 0, "远端没有这个文件"
    if dst.is_file() and dst.stat().st_size == want:
        return name, True, want, "已完整，跳过"
    t0 = time.time()
    r = subprocess.run([PY, "-u", str(G / "ssh_run.py"), "--env", env,
                        "get", f"{REMOTE}/{name}", str(dst)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=14400)
    if r.returncode != 0:
        return name, False, 0, f"下载失败：{(r.stderr or '')[-100:]}"
    got = dst.stat().st_size if dst.is_file() else -1
    el = time.time() - t0
    if got != want:
        return name, False, got, f"**字节数不符** {got} != {want}"
    return name, True, got, f"{got/2**30:.2f} GB · {el:.0f}s ({got/2**20/max(el,1):.2f} MB/s)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="gpu.env.nma1b")
    a = ap.parse_args()

    DST.mkdir(parents=True, exist_ok=True)
    say(f"目标 {DST}")
    say(f"{len(FILES)} 个文件 · {N} 并发 · 远端 {REMOTE}（**只读，不删**）")

    #: 先看远端总大小，给个预期
    names = " ".join(FILES)
    rc, out = ssh(a.env, f"cd {REMOTE} && du -cb {names} 2>/dev/null | tail -1", 180)
    tot_expected = last_int(out)
    say(f"远端合计 {tot_expected/2**30:.2f} GB")

    ok_n = 0
    got_total = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=N) as ex:
        for name, ok, size, msg in ex.map(lambda n: one(a.env, n), FILES):
            if ok:
                ok_n += 1
                got_total += size
                say(f"  ✓ {name:22s} {msg}")
            else:
                say(f"  ✗ {name:22s} {msg}")

    el = time.time() - t0
    say("=" * 70)
    say(f"完成 {ok_n}/{len(FILES)} · **{got_total/2**30:.2f} GB** · "
        f"{el/60:.1f} 分 · {got_total/2**20/max(el,1):.2f} MB/s")
    if got_total >= tot_expected * 0.999:
        say("✅ 全部到位，字节数校验通过")
        say("   现在盒子上的这 9 个有本地副本了，**要不要删由你决定**")
    else:
        say("⚠️ 有缺失，别删远端任何东西")
    return 0 if ok_n == len(FILES) else 2


if __name__ == "__main__":
    sys.exit(main())
