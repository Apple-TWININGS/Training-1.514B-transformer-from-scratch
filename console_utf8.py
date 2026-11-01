"""让命令行输出在中文字 Windows 上也能活下来。

问题
----
本仓库所有 CLI 的输出都是中文，还夹着 ``❌`` ``⚠️`` ``✓`` 和 ``¥``。
这些字符在 GBK 里编不出来。当 stdout **不是控制台**而是管道或重定向文件时
（``python -m research.sweep ... > log.txt``、``| Tee-Object``、CI 里捕获输出、
以及任何 ``subprocess.run(capture_output=True)``），CPython 用的是**本地编码**
（中文 Windows = cp936/GBK）而不是控制台编码，于是：

    UnicodeEncodeError: 'gbk' codec can't encode character '\\u274c'

这个故障最坏的地方是它的**症状与原因完全不相干**：
脚本已经连上机器、跑完了训练、算对了所有数字，只在最后打印一行时崩掉。
看到 traceback 的人会去查 SSH、查网络、查参数 —— 而真正的问题是一句 ``print``。
实测踩过两次：一次在这里的测试套件（报「退出码 1」，看起来像 CLI 坏了），
一次在 ``_dsh_gpu/ssh_run.py``（打印远程日志里的 ``¥`` 时崩，看起来像连不上）。

为什么不能靠设环境变量解决
--------------------------
``PYTHONIOENCODING=utf-8`` 有效，但它要求**每一个调用点**都记得设 ——
包括 shell 脚本、CI 配置、看护脚本、以及未来某个人的临时命令。
漏一个就复现一次，而且是在最不容易怀疑的地方复现。

为什么用 ``errors="replace"`` 而不是 ``errors="strict"``
-------------------------------------------------------
这里的目标是「不再因为一行日志崩掉」，不是「保证编码正确」。
中文与 emoji 在 UTF-8 下本来就编得出，替换只是兜底：万一真遇到编不出的字符，
宁可打一个 ``?`` 也绝不抛异常。日志里的 ``?`` 能被看见并被修，
抛异常则会连带丢掉**整次运行**。

用法：在 CLI 的 ``main()`` 开头调一次即可。
"""

from __future__ import annotations

import sys
from typing import Any

#: 统一的输出编码。UTF-8 是本仓库所有文本文件、语料、结果的既定编码
#: （见 ``tests/test_text_encoding.py``），命令行输出没理由例外。
ENCODING = "utf-8"


def enable_utf8_output(*streams: Any) -> list[str]:
    """把 ``streams``（默认 stdout + stderr）重设为 UTF-8，返回改过的流名。

    幂等、无异常：不支持 ``reconfigure`` 的流（例如 pytest 的捕获对象、
    被替换成 StringIO 的 stdout）会被安静跳过 —— 那些场景本来就不会
    用本地编码去编码，不需要也不应该干预。
    """
    targets = streams or (sys.stdout, sys.stderr)
    changed: list[str] = []
    for stream in targets:
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding=ENCODING, errors="replace")
        except (ValueError, OSError):
            # 流已关闭 / 已分离：没有可改的东西，跳过。
            continue
        changed.append(getattr(stream, "name", repr(stream)))
    return changed
