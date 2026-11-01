"""``.gitignore`` 的结果白名单不能漏。

``.gitignore`` 对实验结果用的是「全忽略 + 白名单」结构：

    research/results/*
    !research/results/pilot-s.jsonl
    ...

它有一个**静默失效模式**：新增一个结果文件时忘了加白名单，它就不会入库，
而且没有任何提示 —— 文件在磁盘上好好的、分析照跑、报告照出，只有 git 里没有。

实测踩到过（2026-10-02）：``pilot-s-md.jsonl``（128 KB，域稳健性臂的全部证据）
在 ``git commit`` 报「6 files changed」、``git status`` 报「干净」的假象下
被漏掉了。是事后单独查 ``git ls-files`` 才发现的。

⚠️ 第一版只查 `pilot-` 前缀，于是**非 pilot 的产物漏加白名单时它照样全绿**。
实测 2026-10-04：磁盘上 50 个产物里有 8 个真产物（`notes-probe` ×2、
`posttrain-mc` ×5、`fertility-crossdomain` ×1）不在 HEAD 的白名单里，这条测试
一声没吭。现在改成「除 `_` 开头的临时产物外，全都要有白名单」。

这个测试把「漏掉」变成一次失败，而不是一次沉默。
"""

from __future__ import annotations

import fnmatch
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
GITIGNORE = ROOT / ".gitignore"

# 除 `_` 开头的临时产物（`_smoke-evalwin.json` 这类）外，**每个**文件都要有白名单。
# 原先只查 `pilot-` 前缀，非 pilot 的产物绕过了守卫 —— 实测 2026-10-04 漏了 8 个。
SCRATCH_PREFIX = "_"


def _allowlisted() -> set[str]:
    """``.gitignore`` 里 ``!research/results/<名字>`` 的那些名字（可能是 glob）。"""
    out = set()
    for line in GITIGNORE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("!research/results/"):
            out.add(line[len("!research/results/"):])
    return out


def _scan(results: pathlib.Path, allow: set[str]) -> tuple[list[str], int]:
    """``(没有白名单的名字, 检查过的文件数)``。``_`` 开头的临时产物不参与。"""
    missing: list[str] = []
    checked = 0
    for p in sorted(results.iterdir()):
        if not p.is_file() or p.name.startswith(SCRATCH_PREFIX):
            continue
        checked += 1
        if any(fnmatch.fnmatch(p.name, pat) for pat in allow):
            continue
        missing.append(p.name)
    return missing, checked


def test_every_result_artifact_is_allowlisted():
    """磁盘上每个结果产物都必须在白名单里 —— 否则它不会入库。"""
    assert RESULTS.is_dir(), f"找不到 {RESULTS}"
    allow = _allowlisted()
    assert allow, ".gitignore 里一条结果白名单都没有？"

    missing, checked = _scan(RESULTS, allow)
    # 过滤条件写错（比如把 `startswith` 写成 `not startswith`）会让上面那条断言形同虚设
    assert checked >= 40, f"只检查了 {checked} 个产物 —— 过滤条件写错了"

    assert not missing, (
        "这些结果文件没有 .gitignore 白名单，不会被提交：\n  "
        + "\n  ".join(missing)
        + "\n在 .gitignore 里加 `!research/results/<名字>`。"
    )


def test_the_scan_catches_an_unlisted_artifact(tmp_path):
    """反向自测：没白名单的产物必须被抓住，`_` 开头的临时产物必须放过。

    没有这条，上面那条测试可以因为「过滤条件写反」而永久全绿 —— 而它守的正是
    「静默失效」，自己静默失效了没人会发现。
    """
    (tmp_path / "pilot-brandnew.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "_scratch.json").write_text("{}\n", encoding="utf-8")
    missing, checked = _scan(tmp_path, {"pilot-s.jsonl"})
    assert missing == ["pilot-brandnew.jsonl"], missing
    assert checked == 1, checked


def test_allowlist_has_no_stale_entries_for_deleted_files():
    """反向检查：白名单指向一个不存在的文件时，说明文件名写错了。

    写错的名字不会报错 —— 它只是**永远不生效**，于是真正的文件继续被忽略。
    这正是「加了白名单却仍然没入库」最可能的成因，所以两个方向都要测。

    例外是**预先登记的未来产物**（下面的 ``PENDING``）：确认实验还没跑到那里，
    先占好白名单，等文件出现时自动生效。它们必须在此显式列出，不能靠猜 ——
    否则这个测试就抓不住真正的拼写错误了。
    """
    # 已确认「实验设计里有、但还没跑出来」的产物。
    # 加进来之前先确认真的是这个原因（比如「在机器上但没下载」不算 —— 那是遗漏）。
    PENDING = {
        "pilot-m.jsonl", "pilot-m.md", "pilot-m-analysis.md",
    }
    allow = _allowlisted()
    stray = [pat for pat in sorted(allow)
             if "*" not in pat and pat not in PENDING
             and not (RESULTS / pat).exists()]
    assert not stray, (
        "白名单里有指向不存在文件的名字（多半是拼错了）：\n  "
        + "\n  ".join(stray)
    )


def test_pending_allowlist_entries_are_not_secretly_done():
    """预先登记的名字一旦真的产出了，就该从 ``PENDING`` 里删掉。

    留着不会出错，但会让上面那个测试对这几个名字永久失明 ——
    于是它们**以后**拼错了也没人管。
    """
    PENDING = {
        "pilot-m.jsonl", "pilot-m.md", "pilot-m-analysis.md",
    }
    arrived = sorted(n for n in PENDING if (RESULTS / n).exists())
    assert not arrived, (
        "这些产物已经跑出来了，请把它们从本文件的 PENDING 里删掉：\n  "
        + "\n  ".join(arrived)
    )


def test_gitignore_keeps_the_global_result_ignore():
    """白名单是叠加在 ``research/results/*`` 之上的；那一行不能被删掉。

    删掉它白名单仍然「看起来正常」，但所有没列出的产物会开始入库 ——
    包括体积大、可由脚本重建的中间产物。
    """
    text = GITIGNORE.read_text(encoding="utf-8")
    assert "research/results/*" in text, (
        "全忽略那一行没了 —— 白名单会失去意义，未列出的产物会开始入库"
    )
