"""AutoDL / GPU 机器的 SSH 助手（paramiko）。

为什么不用系统 ssh
------------------
OpenSSH **故意**不提供非交互传密码的方式（没有 sshpass / plink 时就没辙）。
paramiko 能在一次调用里连上、执行、取回 stdout/stderr/退出码，
也顺带解决 PowerShell 5.1 那套引号地狱 —— 远程命令从**文件**读，
不经 shell 插值，中文与引号都不会被吃掉。

凭据放在同目录的 gpu.env（本文件之外，且整个目录在仓库之外，
避免密码被 git 收进去）。用完记得删。

用法：
    python ssh_run.py -f probe.sh          # 把 probe.sh 的内容当远程脚本执行
    python ssh_run.py put <本地> <远程>     # 上传
    python ssh_run.py get <远程> <本地>     # 下载
"""

from __future__ import annotations

import os
import pathlib
import sys
import time
from pathlib import Path

import paramiko

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE / "gpu.env"

# 本机（中文 Windows）默认 stdout 编码是 GBK，而远程日志里有 ¥、❌、⚠️ 这类
# 字符。不重设的话，脚本**能连上、能执行、结果也对**，却在最后打印的一步崩掉：
#     UnicodeEncodeError: 'gbk' codec can't encode character '\xa5'
# 实测踩过 —— 看到的是一整个 traceback，会误以为 SSH 出问题。
# errors="replace" 保证宁可打问号也不抛异常。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # 被重定向成不支持 reconfigure 的对象
        pass


def _cfg() -> dict:
    """凭据来源：``--env <文件>`` > ``$GPU_ENV`` > 默认 ``gpu.env`` > 环境变量。

    为什么要有「选文件」这一条：现在**同时在跑两台机器**（A800 上补 S 档种子、
    5090 上跑 L 档多域），而 `gpu.env` 只能存一份。没有这个开关，切机器就得
    手工改文件 —— 而改文件是会忘的，忘掉的表现是「明明连对了却连到另一台」。
    """
    cfg: dict[str, str] = {}
    env_file = ENV_FILE
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--env" and i + 1 < len(argv):
            env_file = Path(argv[i + 1])
    if os.environ.get("GPU_ENV"):
        env_file = Path(os.environ["GPU_ENV"])
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    for key in ("GPU_HOST", "GPU_PORT", "GPU_USER", "GPU_PASS"):
        if os.environ.get(key):
            cfg[key] = os.environ[key]
    missing = [k for k in ("GPU_HOST", "GPU_PORT", "GPU_USER", "GPU_PASS") if not cfg.get(k)]
    if missing:
        raise SystemExit(f"缺少配置 {missing}；写进 {env_file} 或设成环境变量")
    cfg["_source"] = str(env_file)
    return cfg


def connect() -> paramiko.SSHClient:
    """连接（带重试）。

    ⚠️ **banner 错误必须重试**：训练满载时 sshd 起 session 很慢，
    ``SSHException: Error reading SSH protocol banner`` 会间歇性冒出来 ——
    实测今天出现三次，每次都像「机器挂了」，其实下一条命令就通。
    不重试的代价是：一个跑了整天的脚本在中途死掉，而人以为机器没了。
    """
    cfg = _cfg()
    last: Exception | None = None
    for attempt in range(1, 6):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                cfg["GPU_HOST"],
                port=int(cfg["GPU_PORT"]),
                username=cfg["GPU_USER"],
                password=cfg["GPU_PASS"],
                timeout=45,
                banner_timeout=120,      # 满载时 banner 可能 60 s 才来
                auth_timeout=120,
                look_for_keys=False,
                allow_agent=False,
            )
            if attempt > 1:
                print(f"[ssh] 第 {attempt} 次连上（前 {attempt - 1} 次是 banner 超时）",
                      file=sys.stderr)
            return client
        except (paramiko.SSHException, OSError) as e:
            last = e
            client.close()
            time.sleep(4 * attempt)
    raise SystemExit(f"连接 {cfg['GPU_HOST']}:{cfg['GPU_PORT']} 失败（重试 5 次）：{last}")


def run(client: paramiko.SSHClient, cmd: str, timeout: int = 3600) -> int:
    _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    if out:
        sys.stdout.write(out)
    if err:
        sys.stdout.write("\n[stderr]\n" + err)
    sys.stdout.write(f"\n[exit code: {rc}]\n")
    return rc


def put_dir(sftp, local: Path, remote: str) -> tuple[int, int]:
    """递归上传目录，**传完逐个核对大小**。

    ## 为什么要核对

    这个项目被「传了一半的权重」坑过一次：盒子上那份 `sftXL-xlv11.pt` 只有 63 MB
    （1.28 GB 的残片），直到 `torch.load` 报 `PytorchStreamReader ... central directory`
    才发现。**sftp 传完后字节数是否相等，是唯一能在跑之前发现这件事的检查。**

    ## 跳过什么

    `.cache/`、`__pycache__/`：huggingface 的下载缓存与本机字节码，传过去没用还占盘
    （盒子只剩 7 GB）。
    """
    SKIP = {".cache", "__pycache__", ".git", ".ipynb_checkpoints"}
    files: list[Path] = []
    for p in sorted(local.rglob("*")):
        if any(part in SKIP for part in p.relative_to(local).parts):
            continue
        if p.is_file():
            files.append(p)
    made: set[str] = set()
    total = 0
    for i, p in enumerate(files, 1):
        rel = p.relative_to(local)
        rpath = f"{remote}/{rel.as_posix()}"
        rdir = str(pathlib.PurePosixPath(rpath).parent)
        if rdir not in made:
            #: `-p` 语义自己实现：逐级建，已存在就跳过（sftp.mkdir 对已存在会抛）
            parts = pathlib.PurePosixPath(rdir).parts
            cur = ""
            for seg in parts:
                cur = f"{cur}/{seg}" if cur else seg
                if cur and cur not in made:
                    try:
                        sftp.mkdir(cur)
                    except OSError:
                        pass
                    made.add(cur)
        sftp.put(str(p), rpath)
        total += p.stat().st_size
        print(f"  [{i}/{len(files)}] {rel.as_posix()}  {p.stat().st_size:,} B", flush=True)
    print(f"\n上传 {len(files)} 个文件 · 本地合计 {total:,} B ⇒ 核对远端：")
    bad = 0
    for p in files:
        rel = p.relative_to(local)
        rpath = f"{remote}/{rel.as_posix()}"
        rs = sftp.stat(rpath).st_size
        ls = p.stat().st_size
        if rs != ls:
            print(f"  ✗ {rel.as_posix()}：远端 {rs:,} != 本地 {ls:,}")
            bad += 1
    print(f"  {'✓ 全部一致' if not bad else f'✗ {bad} 个文件大小不符 —— 别拿它去跑'}")
    return len(files), bad


def main() -> int:
    args = sys.argv[1:]
    # `--env <文件>` 是**本工具的开关**，不能当成远程命令的一部分 —— 不摘掉的话
    # 它会以 `--env xxx` 的形式被丢给 bash 执行。
    if "--env" in args:
        i = args.index("--env")
        args = args[:i] + args[i + 2 :]
    if not args:
        raise SystemExit(__doc__)
    client = connect()
    try:
        if args[0] == "-f":
            script = Path(args[1]).read_text(encoding="utf-8")
            return run(client, script)
        if args[0] == "put":
            sftp = client.open_sftp()
            local = Path(args[1])
            if local.is_dir():                     #: 目录：递归 + 核大小（见 put_dir）
                _, bad = put_dir(sftp, local, args[2])
                sftp.close()
                return 1 if bad else 0
            sftp.put(args[1], args[2])
            size = sftp.stat(args[2]).st_size
            print(f"上传完成 {args[1]} -> {args[2]}  ({size:,} B)")
            sftp.close()
            return 0
        if args[0] == "get":
            sftp = client.open_sftp()
            sftp.get(args[1], args[2])
            print(f"下载完成 {args[1]} -> {args[2]}")
            sftp.close()
            return 0
        return run(client, " ".join(args))
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
