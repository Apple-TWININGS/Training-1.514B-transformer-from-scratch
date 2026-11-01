# -*- coding: utf-8 -*-
"""500M 存盘备份：把 `*.latest.pt` / `*.best.pt` 快照到本地 `E:\\模型权重备份\\500M\\`。

为什么必须做（不是"以防万一"，是已知形状）：
`research/pretrain500.py` 存 `*.latest.pt` 是 **原地覆盖**，没有 tmp+rename
⇒ 写一半被打断，唯一的最新权重就成废文件，只剩几小时前的 `best.pt`。
两条腿分别还要跑 78 h / 52 h，中间任何一次 IO 抖动都可能撞上。

四条保守设计：

    1. **不碰远端**：只读（`cat`），不 mv、不删、不重启训练；
    2. **避开写窗**：远端 mtime 距今 < `--min-idle` 秒就跳过这一轮（大概率正在写）；
    3. **拷前拷后对大小**：远端大小在传输前后不一致 ⇒ 认为撞上写入，丢弃这次（不污染快照）；
    4. **本机校验 zip**：`.pt` 是 zip 容器，`is_zipfile` 只读文件尾，秒级就能判"能不能打开"。

用法：
    python ops/_backup_ckpt.py                 # 快照两条腿的 latest/best + metric 日志
    python ops/_backup_ckpt.py --keep 3        # 保留最近 3 份
    python ops/_backup_ckpt.py --only M500     # 只备一条腿
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SSH = ROOT.parent / "_dsh_gpu" / "ssh_run.py"
PY = sys.executable
ENV = str(ROOT.parent / "_dsh_gpu" / "gpu.env.nma1b")
REMOTE = "/root/autodl-tmp/pretrain500"
DEST = pathlib.Path(r"E:\模型权重备份\500M")
TAGS = ("M500", "M500L")


def ssh_script(script: str, timeout: int = 120) -> str:
    """短命令用 `ssh_run.py`；**大文件不走它**（见 `stream()` 里为什么）。"""
    tmp = HERE / "_bk_tmp.sh"
    tmp.write_text(script.replace("\r\n", "\n"), encoding="utf-8")
    out = subprocess.run([PY, str(SSH), "--env", ENV, "-f", str(tmp)],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"ssh 失败：{(out.stderr or out.stdout)[-300:]}")
    #: 末尾那行 `[exit code: N]` 是 `ssh_run.py` 给人看的标记，解析前必须去掉
    return "\n".join(x for x in out.stdout.splitlines() if not x.startswith("[exit code:"))


#: ⚠️ 大文件**不能**走 `ssh_run.py`：它会在 stdout 末尾补一行 `[exit code: N]`，
#: 于是"收到的字节数 = 远端大小 + 18"，校验必然失败（实测就是这样把两个文件判成撞写入的）。
#: 所以流式部分直接用 paramiko 的 exec 通道 —— 收多少字节就是多少字节。
sys.path.insert(0, str(SSH.parent))
#: `ssh_run._cfg()` 先看 `--env`、再看 `$GPU_ENV`；我们是在**自己的**进程里调它，
#: argv 里没有 `--env`，所以要显式设 `$GPU_ENV` —— 否则它会退回默认 `gpu.env`
#: （那是**另一台盒子**，表现为"连不上 35487 端口"）。
os.environ["GPU_ENV"] = ENV
from ssh_run import connect as _connect  # noqa: E402


def stat_remote(name: str) -> tuple[int, int]:
    """返回 `(mtime, size)`；不存在就是 `(0, 0)`。"""
    client = _connect()
    try:
        _, stdout, _ = client.exec_command(f"stat -c '%Y %s' {REMOTE}/{name} 2>/dev/null || echo '0 0'")
        line = stdout.read().decode("utf-8", "replace").strip().splitlines()[-1]
    finally:
        client.close()
    p = line.split()
    return (int(p[0]), int(p[1])) if len(p) >= 2 else (0, 0)


def stream(remote_name: str, dest: pathlib.Path, size: int, min_idle: float) -> bool:
    """把远端文件拉回来：`.pt` 先在**盒子上**做一份快照，再拉快照。

    为什么多这一步：`latest.pt` 每 ~20 分钟被**原地重写**，而这条链路只有 ~1 MB/s
    ⇒ 拉 1.17 GB 要 ~20 分钟，正好和写窗口撞上（实测：拉完前后大小不一致，白拉一整轮）。
    改成：`cp latest.pt latest.snap`（盒内几秒）→ 校验快照与源大小一致 → 拉快照（冻结，不再变）
    → 删快照。多花几秒，换掉「永远拉不完」这个死循环。
    """
    mtime, now_size = stat_remote(remote_name)
    if not now_size:
        print(f"  跳过 {remote_name}：远端不存在")
        return False
    if time.time() - mtime < min_idle:
        print(f"  跳过 {remote_name}：{time.time() - mtime:.0f} s 前刚写过（< {min_idle:.0f} s，大概率正在写）")
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = remote_name
    snap_name = ""
    if remote_name.endswith(".pt"):
        snap_name = f"{remote_name}.snap"
        out = ssh_script("\n".join([
            "set -u",
            f"cd {REMOTE}",
            f"rm -f {snap_name}",
            f"cp {remote_name} {snap_name}",
            f"stat -c '%s' {remote_name} {snap_name}",
        ]) + "\n")
        sizes = [x.strip() for x in out.splitlines() if x.strip().isdigit()]
        ssh_script(f"true\n", timeout=30)
        if len(sizes) < 2 or sizes[-1] != sizes[-2]:
            ssh_script(f"rm -f {REMOTE}/{snap_name}\n", timeout=60)
            print(f"  ✗ {remote_name}：盒内快照前后大小不一致（{sizes}）⇒ 撞上写入，跳过这轮")
            return False
        src, size = snap_name, int(sizes[-1])
    t0, got = time.time(), 0
    client = _connect()
    try:
        ch = client.get_transport().open_session()
        ch.settimeout(None)
        ch.exec_command(f"cat {REMOTE}/{src}")
        with tmp.open("wb") as f:
            while True:
                buf = ch.recv(1 << 20)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
        ch.close()
    finally:
        client.close()
    if snap_name:
        ssh_script(f"rm -f {REMOTE}/{snap_name}\n", timeout=60)
    if got != size:
        tmp.unlink(missing_ok=True)
        print(f"  ✗ {remote_name}：期望 {size} B，收到 {got} B ⇒ 丢弃")
        return False
    if dest.suffix == ".pt" and not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        print(f"  ✗ {remote_name}：本机 zip 校验不过，丢弃")
        return False
    tmp.replace(dest)
    print(f"  ✓ {remote_name} → {dest.name}（{got / 1e6:.0f} MB，{got / 1e6 / max(1e-6, time.time() - t0):.1f} MB/s）")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--min-idle", type=float, default=120.0, help="远端 mtime 距今小于这个秒数就跳过")
    ap.add_argument("--dest", default=str(DEST))
    ap.add_argument("--files", default="", help="只备这些远端文件名（逗号分隔，调试/小文件用）")
    a = ap.parse_args()

    dest_root = pathlib.Path(a.dest)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tags = [t for t in TAGS if not a.only or t == a.only]
    ok = 0
    for tag in tags:
        snap = dest_root / tag / stamp
        snap.mkdir(parents=True, exist_ok=True)
        print(f"[{tag}] → {snap}")
        wanted = [x.strip() for x in a.files.split(",") if x.strip()]
        for name, suffix in ((f"{tag}.latest.pt", "latest.pt"), (f"{tag}.best.pt", "best.pt")):
            if wanted and name not in wanted:
                continue
            mtime, size = stat_remote(name)
            if stream(name, snap / f"{tag}.{suffix}", size, a.min_idle):
                ok += 1
                #: 顺手记一份"这份快照对应哪一步"，恢复时不用去翻日志
                try:
                    info = ssh_script(f"tail -n 1 {REMOTE}/{tag}.jsonl 2>/dev/null\n").strip()
                    rec = json.loads(info)
                    (snap / "step.json").write_text(json.dumps(
                        {"source": name, "step": rec.get("step"), "of": rec.get("of"),
                         "loss": rec.get("loss"), "snapshot": stamp}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
                except (RuntimeError, json.JSONDecodeError):
                    pass
        #: metric 日志很小，直接带走（这是唯一能重建曲线的原始数据）
        for ext in (".jsonl", ".best.json"):
            name = f"{tag}{ext}"
            _, size = stat_remote(name)
            if size and size < 50 * 1024 * 1024:
                stream(name, snap / name, size, 0.0)
        #: 轮转：只保留最近 --keep 份快照（按目录名的时间戳排序）
        snaps = sorted([p for p in (dest_root / tag).iterdir() if p.is_dir()], key=lambda p: p.name)
        for old in snaps[:-a.keep] if a.keep > 0 else []:
            shutil.rmtree(old, ignore_errors=True)
            print(f"  轮转：删掉旧快照 {old.name}")
    print(f"\n完成 {ok} 个文件 · 目标 {dest_root} · 时间 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
