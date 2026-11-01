"""CLI 输出编码：**不许因为打印一行中文就崩掉**。

这个文件守的是一类症状与原因完全不相干的故障。实测踩过两次：

1. 本套件里 ``test_the_documented_cli_command_actually_runs`` 报「退出码 1」，
   看起来像 CLI 坏了 —— 实际是子进程的 stdout 是管道，CPython 用本地编码
   （中文 Windows = GBK），而 CLI 要打印 ``❌``，GBK 编不出来。
2. ``_dsh_gpu/ssh_run.py`` 打印远程日志里的 ``¥`` 时抛
   ``UnicodeEncodeError: 'gbk' codec can't encode character '\\xa5'``，
   看起来像 SSH 连不上。

两次都是「活干完了、数字也对，只在最后一行输出时死」。
修法见 :mod:`console_utf8`（CLI 在 ``main()`` 开头把自己切到 UTF-8）。

这里钉两件事：
* **每个** CLI 都接了这个开关 —— 靠 :func:`test_every_cli_enables_utf8_output`
  枚举仓库里的 ``main()``，新加的 CLI 忘了接线就会红。
* 接线**真的有用** —— 靠 :func:`test_cli_survives_a_legacy_console_encoding`
  把一个 ASCII 控制台硬塞给它。没有这个测试，上面那个「接线存在性」测试
  可以全绿而功能照样是坏的。
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from research.budget import PROJECT

#: 仓库里可能带 CLI 的目录。``.venv`` / 缓存目录不参与。
CLI_GLOBS = ("*.py", "data/*.py", "research/*.py")

SKIP_NAMES = {"console_utf8.py"}


def iter_cli_modules() -> list[Path]:
    """所有含**模块级** ``main()`` 的源文件。

    用 ast 而不是文本匹配 ``"def main("``：缩进的 ``main()``（嵌套函数、
    ``if __name__`` 里面的局部函数）不是 CLI 入口，不该被这条测试绑架。
    """
    out: list[Path] = []
    for pattern in CLI_GLOBS:
        for path in sorted(PROJECT.glob(pattern)):
            if path.name in SKIP_NAMES or "__pycache__" in path.parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):  # pragma: no cover
                continue
            if any(
                isinstance(node, ast.FunctionDef) and node.name == "main"
                for node in tree.body
            ):
                out.append(path)
    return out


CLI_MODULES = iter_cli_modules()
CLI_IDS = [str(p.relative_to(PROJECT)) for p in CLI_MODULES]


def test_the_cli_list_is_not_empty():
    """防止上面的枚举悄悄变成空列表 —— 那样下面那条测试会「全绿」。"""
    assert len(CLI_MODULES) >= 10, CLI_IDS


@pytest.mark.parametrize("path", CLI_MODULES, ids=CLI_IDS)
def test_every_cli_enables_utf8_output(path: Path):
    """``main()`` 里必须调 ``enable_utf8_output()``。

    位置不强制（开头就行，靠惯例），但必须在 ``main()`` 的**函数体**里 ——
    写在模块层不行：那会在 ``import`` 时（包括被测试导入时）产生副作用，
    而且 argparse 之前的报错也走不到。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = {
        node.func.id
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "enable_utf8_output" in calls, (
        f"{path.relative_to(PROJECT)} 的 main() 没有调用 enable_utf8_output()。\n"
        f"在中文 Windows 上，stdout 被重定向（管道 / > 文件 / CI 捕获）时\n"
        f"CPython 会用 GBK，任何一句带 emoji 或 ¥ 的 print 都会让整个进程失败。\n"
        f"修法：`from console_utf8 import enable_utf8_output` 然后在 main() 开头调一次。"
    )


def test_cli_survives_a_legacy_console_encoding(tmp_path: Path):
    """把一个「ASCII 控制台」塞给 CLI：它必须照跑不误。

    ``PYTHONIOENCODING=ascii`` 比 GBK 更狠（连中文都编不出），是这台机器上
    最容易复现的恶意环境。断言两件事：退出码为 0，**并且**中文原样出现在
    stdout 里 —— 后者排除了「用 errors='replace' 把结果打成一堆 ?」这种
    「不崩但也没用」的假修复。
    """
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    out = tmp_path / "ascii-console.jsonl"
    proc = subprocess.run(
        [
            sys.executable, "-m", "research.sweep",
            "--sweep", str(PROJECT / "research" / "sweeps" / "pilot-smoke.yaml"),
            "--out", str(out),
            "--dry-run",
        ],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, (
        f"CLI 在 ASCII 控制台下崩溃（退出码 {proc.returncode}）：\n"
        f"{proc.stdout}\n{proc.stderr}"
    )
    assert "计划" in proc.stdout, (
        f"中文没有原样输出 —— 只有 '?' 说明是「能跑但没用」：\n{proc.stdout}"
    )
    assert "UnicodeEncodeError" not in proc.stderr, proc.stderr
