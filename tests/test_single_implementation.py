"""**同一件事只许有一份实现** —— 把它变成一条机械守卫，而不是一句人话。

为什么单独测
------------
今晚为「同一件事两份实现」栽过三次：显存外推有两个模型（→ runbook §7.14）、
fertility 恒等式有两份逻辑（外部脚本 + 仓库内），以及**测试撞车** ——
同一个恒等式被两条线各写了一份测试。

所以这里钉住一条规矩：**canonical 实现只许有一处**（`research/` 下的那个模块），
**别处只能 `import`**。谁为了图快再抄一份，这条就红。

⚠️ 为什么现在只禁「多」、不要求「恰好 1」：正主（`research/fertility_guard.py`）
由另一条线在落地，**此刻可能还没提交** ⇒ 在干净检出里它**不存在**，
这时写死 `== 1` 会红 —— **但那是红在「缺席」这个错的理由上**。
正主一旦存在，本文件立刻升级为「恰好一处，且就在正主那里」。
"""

from __future__ import annotations

import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

GUARDED = "check_char_identity"
CANONICAL = pathlib.Path("research") / "fertility_guard.py"

#: 与 `tests/test_comment_policy.py` 同一套约定：草稿/临时文件不是「实现」，
#: 扫它们只会让守卫在别人的临时工作区上误报。
SKIP_DIRS = (".git/", "corpus/", "__pycache__/", ".pytest_tmp/", ".venv/", ".cache/")
DIRTY_PREFIXES = ("_scratch", "_smoke")


def _skipped(rel: str) -> bool:
    if any(d in rel for d in SKIP_DIRS):
        return True
    return any(part.startswith(DIRTY_PREFIXES) for part in rel.split("/"))


def _definitions() -> dict[str, int]:
    """全仓扫函数定义，返回 ``{相对路径: 定义次数}``（语法错误的文件跳过）。"""
    found: dict[str, int] = {}
    for p in sorted(PROJECT.rglob("*.py")):
        rel = p.relative_to(PROJECT).as_posix()
        if _skipped(rel):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        n = sum(1 for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == GUARDED)
        if n:
            found[rel] = n
    return found


def test_only_the_canonical_module_defines_the_guard():
    """⭐ 第二份实现出现时这条会红 —— 那正是我们要的（§7.14 那条纪律的可执行版）。"""
    found = _definitions()
    copies = {k: v for k, v in found.items() if k != CANONICAL.as_posix()}
    assert not copies, (
        f"{GUARDED} 出现了第二份实现：{copies}\n"
        f"  规矩：只许 {CANONICAL.as_posix()} 定义它，别处请 import（照抄一份就是今晚栽过的那个坑）"
    )
    if CANONICAL.is_file():
        assert found.get(CANONICAL.as_posix()) == 1, (
            f"正主里应当**恰好一个**定义，实得 {found} —— 若它搬了家，请同步改本文件的 CANONICAL"
        )
