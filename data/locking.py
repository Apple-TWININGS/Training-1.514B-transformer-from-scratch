"""跨进程文件锁 —— ``research/jsonl.py`` 与 ``data/pipeline.py`` 共用一份实现。

为什么必须是共享的
------------------
两处都需要「同一份文件被多个进程同时改」的安全写：

- ``research/jsonl.py``：``--shard`` 多进程并发追加同一个结果 JSONL；
- ``data/pipeline.py``：多个 ``stage_tokenize`` 并行时并发更新同一个 manifest。

各自写一份锁，就会各自演化（一处修好了另一处还漏着），而这个项目已经因为
「同一件事存在多份副本」被坑过多次。锁这种东西更不能有两份。

为什么需要锁（而不是「写一次就够了」）
--------------------------------------
``O_APPEND`` 的原子性**并非处处成立** —— Windows 上完全没有。本项目实测过：
多线程并发对同一文件做单次 ``write``，100 行只落地 81 行。
所以锁是主保障，原子写只是第二道。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def acquire_lock(fileno: int) -> None:
    """对已打开的文件描述符取排他锁（跨进程有效）。"""
    if os.name == "nt":
        import msvcrt

        # msvcrt 锁的是**字节区间**，从当前位置起算；统一锁第 0 个字节
        os.lseek(fileno, 0, os.SEEK_SET)
        msvcrt.locking(fileno, msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        # flock 作用于整个文件，与文件长度无关
        fcntl.flock(fileno, fcntl.LOCK_EX)


def release_lock(fileno: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fileno, 0, os.SEEK_SET)
            msvcrt.locking(fileno, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fileno, fcntl.LOCK_UN)
    except OSError:  # pragma: no cover - 关闭 fd 时锁本就会释放
        pass


@contextmanager
def file_lock(path: str | Path, *, suffix: str = ".lock") -> Iterator[Path]:
    """以 ``path + suffix`` 为锁文件，持锁执行一段代码。

    用**独立的锁文件**而不是锁目标文件本身：目标文件常常需要被整体重写
    （读—改—写），而对一个马上要截断重写的文件持锁容易把锁语义搅乱。
    锁文件单独存在、内容无关紧要。

    用法::

        with file_lock(manifest_path):
            ...读—改—写...
    """
    lock_path = Path(str(path) + suffix)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # a+ ：不存在则创建，且不会截断任何东西
    with open(lock_path, "a+", encoding="utf-8") as handle:
        acquire_lock(handle.fileno())
        try:
            yield lock_path
        finally:
            release_lock(handle.fileno())
