"""注释规范（棘轮）：**只许降，不许升**。

规矩见 :func:`check_file` 的三条。为什么先做棘轮而不是一次清完 157 条：
一次性重写 50 个文件的注释，风险是把「不报错但结果错」那类注释一起删掉 ——
而这个仓库的注释里有相当一部分正是防那类事故的。棘轮保证**新的**多余的注释
进不来，同时让存量按文件逐个下降。

降低用量的做法：改完代码跑 ``python -m tests.test_comment_policy --update``，
它会把新的（更低的）数字写回基线。基线**变大**需要显式改这个文件 —— 而那是
一次 code review 就能看见的动作。
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import subprocess
import sys

PROJECT = pathlib.Path(__file__).resolve().parent.parent
BASELINE = pathlib.Path(__file__).resolve().parent / "comment_policy_baseline.json"

SKIP_DIRS = {".git", ".cache", "__pycache__", ".pytest_tmp", ".venv", "site-packages", "corpus",
             "checkpoints", "node_modules", "research/results"}

#: 「在仓库里但不是源码」的草稿/临时路径前缀。它们**不是仓库源码**，却会被
#: :func:`iter_py` 的 ``rglob`` 扫到 —— 实测 10 个根目录 ``_scratch_*.py`` 各 1 条，
#: 把总量从 136 顶到 146。危害不是那 10 条，而是**谁在它们在场时跑一次 ``--update``，
#: 棘轮就按 146 记下来，永久放松且事后看不出来**。所以过滤必须做在这里，
#: 而不是指望「大家记得先删草稿文件」。
DIRTY_PREFIXES = ("_scratch", "_smoke", ".pytest_tmp")

#: 行内注释块上限。长散文属于 docs/ 或 commit message，不属于代码。
MAX_BLOCK = 5
#: 函数/类 docstring 上限；模块头可以长一些（它要讲清这个文件为什么存在）。
MAX_FUNC_DOC = 20
MAX_MOD_DOC = 45
#: ≥3 行的注释块必须含**实测数字**或 ⚠️ —— 这条把「有信息量的多行说明」与
#: 「复述代码在做什么」分开：前者几乎总会带一个数字或一个警告，后者不会。
HAS_SIGNAL = re.compile(r"[0-9]|⚠️")


def is_dirty_path(rel: str) -> bool:
    """``rel`` 是否属于草稿/临时路径（按**路径分量**的前缀判断，不是子串）。"""
    return any(part.startswith(DIRTY_PREFIXES)
               for part in pathlib.PurePosixPath(rel).parts)


def iter_py(root: pathlib.Path = PROJECT):
    """只扫描 git 跟踪的 .py；CI 里不存在本地 ignored 的 dist/ 草稿。"""
    try:
        r = subprocess.run(["git", "ls-files", "*.py"], cwd=str(root), capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=30)
        files = [root / x for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 \
            else sorted(root.rglob("*.py"))
    except (OSError, subprocess.SubprocessError):
        files = sorted(root.rglob("*.py"))
    for p in sorted(files):
        rel = p.relative_to(root).as_posix()
        if any(part in rel for part in SKIP_DIRS) or is_dirty_path(rel):
            continue
        yield p, rel


def check_file(path: pathlib.Path, rel: str) -> list[str]:
    """返回该文件的违规说明列表（空 = 合规）。"""
    bad: list[str] = []
    src = path.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()

    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("#"):
            j = i
            while j < len(lines) and lines[j].strip().startswith("#"):
                j += 1
            n = j - i
            text = "\n".join(lines[i:j])
            if n > MAX_BLOCK:
                bad.append(f"{rel}:{i + 1} 注释块 {n} 行 > {MAX_BLOCK}")
            elif n >= 3 and not HAS_SIGNAL.search(text):
                bad.append(f"{rel}:{i + 1} {n} 行注释块既无数字也无 ⚠️")
            i = j
        else:
            i += 1

    try:
        tree = ast.parse(src)
    except SyntaxError as e:                       # pragma: no cover
        return [f"{rel}: 语法错误 {e}"]
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
            continue
        body = getattr(node, "body", None)
        if not (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            continue
        ds = body[0]
        n = (ds.end_lineno or ds.lineno) - ds.lineno + 1
        limit = MAX_MOD_DOC if isinstance(node, ast.Module) else MAX_FUNC_DOC
        if n > limit:
            kind = "模块" if isinstance(node, ast.Module) else getattr(node, "name", "?")
            bad.append(f"{rel}:{ds.lineno} {kind} docstring {n} 行 > {limit}")
    return bad


def survey() -> dict[str, int]:
    counts: dict[str, int] = {}
    for p, rel in iter_py():
        n = len(check_file(p, rel))
        if n:
            counts[rel] = n
    return counts


def load_baseline() -> dict:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def test_no_file_exceeds_its_baseline():
    """**棘轮**：任何文件的违规数不得超过基线，总数也不得超过。"""
    base = load_baseline()
    now = survey()
    grew = {f: (now.get(f, 0), base["per_file"].get(f, 0)) for f in set(now) | set(base["per_file"])
            if now.get(f, 0) > base["per_file"].get(f, 0)}
    assert not grew, (
        "注释规范违规数上升了（只许降不许升）：\n  "
        + "\n  ".join(f"{f}: {n} > 基线 {b}" for f, (n, b) in grew.items())
        + "\n  多行注释要么带上实测数字/⚠️，要么搬进 docs/。"
    )


def test_baseline_is_not_stale():
    """基线只能紧跟现状或**高于**现状（降下来之后要记得 update，否则棘轮松了）。"""
    base = load_baseline()
    now = survey()
    assert base["total"] >= sum(now.values()), "总数基线低于现状？"
    stale = [f for f, n in base["per_file"].items() if now.get(f, 0) < n * 0.5]
    assert not stale, (
        "这些文件的违规数已经降了一半以上，基线该更新了（跑 --update）："
        f"\n  {stale}"
    )


def test_baseline_is_not_polluted_by_dirty_paths():
    """**基线里出现草稿/临时路径 = 棘轮被永久放松。**

    这是比「某个文件多 10 条」严重得多的独立判据：那 10 条是暂时的（草稿文件迟早删掉），
    而**写进基线的数字是不会自己消失的** —— 后来人只会看到一个「合规」的仓库，
    以及一个再也拽不回来的上限。所以它必须单独失败一次，而不是混在计数里。
    """
    base = load_baseline()
    dirty = sorted(f for f in base["per_file"] if is_dirty_path(f))
    assert not dirty, (
        "基线被草稿/临时路径污染了（棘轮已被永久放松）：\n  "
        + "\n  ".join(dirty)
        + "\n  这些文件不是仓库源码。修法：删掉这些路径后在**干净的工作区**重跑 "
        "`python -m tests.test_comment_policy --update`，并在提交信息里写明是重生成。"
    )


def test_the_dirty_path_filter_actually_fires():
    """反向自测：过滤器一旦失效，上面那条守卫会**静默全绿**。

    仓库里已经踩过这个形状（一个永远通过的测试不算守卫），所以两个方向都要钉：
    草稿路径必须被认出，真实源码路径必须不被误杀 —— 误杀会让整个仓库的注释
    从扫描里消失，那比漏掉几个草稿文件更糟。
    """
    for rel in ("_scratch_dev.py", "_scratch_vec/x.py", "_smoke/mc4.py",
                ".pytest_tmp_posloss/t/x.py", ".pytest_tmp/x.py"):
        assert is_dirty_path(rel), f"草稿路径没被认出：{rel}"
    for rel in ("train.py", "research/fit.py", "tests/test_x.py", "data/pipeline.py",
                "docs/notes.py"):
        assert not is_dirty_path(rel), f"真实源码被误杀：{rel}"


def _update() -> int:
    now = survey()
    BASELINE.write_text(json.dumps(
        {"total": sum(now.values()), "per_file": dict(sorted(now.items()))},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"基线已更新：{sum(now.values())} 条 / {len(now)} 个文件")
    return 0


if __name__ == "__main__":
    if "--update" in sys.argv:
        raise SystemExit(_update())
    bad = [(f, check_file(PROJECT / f, f)) for f, _ in ((r, None) for r in survey())]
    for f, msgs in bad:
        for m in msgs:
            print("  " + m)
    print(f"\n共 {sum(len(m) for _, m in bad)} 条违规")
