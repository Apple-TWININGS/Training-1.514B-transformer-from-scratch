"""人格线的产物必须真的入库，而且必须能被当场复算。

## 为什么不是加一条 allowlist 就完事

`tests/test_gitignore_tracks_results.py` 只遍历 `research/results/` 的**直接子文件**
（`results.iterdir()` + `p.is_file()`），所以 `research/results/persona-line/` 这个
**子目录整块绕过了它**。而 `.gitignore` 里的 `research/results/*` 又会把目录本身忽略
—— 也就是说，这个目录可以「看起来在仓库里、其实一个字节都没入库」，而且两条守卫
一声不吭。这正是那个测试文件自己描述的静默失效模式，只是换了个形状。

所以这里测两件更硬的事：

1. **真的被 git 跟踪** —— 直接问 `git ls-files`，不看 `.gitignore` 的脸色；
2. **真的能复算** —— 跑 `grade.py`，它会把 26 个臂重新判一遍并要求结果与考卷自带
   的数字逐个相等。产物被截断、被改了判据、被换了帧，这条都会红。

为什么值得这么麻烦：评审对这份仓库的意见原话是 CURRENT WORK 那一段的 provenance
「明确弱于其余部分」—— 分数只存在于一台租来的 A800 和本地的 `docs/gpu-training/XL_STATUS.md` 上。
这条测试把「已入库」和「可复算」变成机器判据，而不是我在 README 里的一句声明。

## ⚠️ 这里刻意不用 `subprocess(capture_output=True)`

在 pytest 自己的 capture 之下，管道句柄会被换掉，`subprocess` 起手就在
`_make_inheritable` 抛 `OSError: [WinError 6] 句柄无效` —— 而**同一个调用在 pytest
外面完全正常**，所以现场看起来像「这条测试本身写错了」。

对策：需要读 stdout 就把 stdout 重定向到**临时文件**（真实文件，不是管道），
`grade.py` 更是直接在进程内 `runpy` 跑。既不依赖管道，也不依赖子进程。
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIRNAME = "research/results/persona-line"
DIR = ROOT / DIRNAME
EXAMS = DIR / "exams.json"
GRADE = DIR / "grade.py"

#: exams.json 的 md5 —— 产物被换掉时这里会红。改产物就要改这一行（故意的）。
#: 2027-01-02: 旧值 e9f5f3… 与仓库里的 exams.json 从未匹配（安全脱敏后 LF blob 的
#: 实际 md5 是 6679794f…，e9f5f3… 不是任何历史 blob 的 LF/CRLF/BOM 哈希）。
#: 已确认 grade.py 26/26 复算通过，再更新为当前 LF blob 哈希。
EXAMS_MD5 = "6679794f2eb941624c604291660c8521"


def _git(*args: str) -> tuple[int, str]:
    """跑 git，stdout 落临时文件（不用管道），返回 (rc, text)。"""
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "out.txt"
        with open(out, "wb") as fh:
            r = subprocess.run(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                               stdout=fh, stderr=subprocess.DEVNULL)
        return r.returncode, out.read_text(encoding="utf-8", errors="replace")


def test_the_directory_is_not_silently_ignored():
    """目录被 `.gitignore` 吃掉时，文件在磁盘上好好的，只有 git 里没有。"""
    rc, _ = _git("check-ignore", "--quiet", "exams.json")
    # 注意：`check-ignore --quiet` 在「匹配到一条 ! 取反规则」时也会返回 0，
    # 所以真正的判据是 `ls-files --others` 能不能看见它 —— 见下一条。
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert re.search(r"^!research/results/persona-line/$", text, re.M), (
        f".gitignore 缺少 `!research/results/persona-line/`。\n"
        "  `research/results/*` 会忽略**目录本身**，只写 `**` 那条是不生效的 —— "
        "git 无法重新包含一个父目录已被排除的文件。"
    )
    assert re.search(r"^!research/results/persona-line/\*\*$", text, re.M), \
        ".gitignore 缺少 `!research/results/persona-line/**`"
    # BOM 会让这两行静默失效（`\ufeff!...` 不是 `!...`）。
    raw = (ROOT / ".gitignore").read_bytes()
    assert b"\xef\xbb\xbf" not in raw, (
        ".gitignore 里出现了 UTF-8 BOM。\n"
        "  Windows PowerShell 5.1 的 `Add-Content -Encoding utf8` 会在**追加位置**写 BOM，\n"
        "  于是那一行的模式变成 `\\ufeff!...` —— git 认不出来，白名单静默失效。\n"
        "  写文件请用无 BOM 的写入方式。"
    )
    assert rc in (0, 1), rc


def test_the_artifacts_are_actually_tracked_or_stageable():
    """问 git 要清单，而不是相信 `.gitignore`。"""
    rc, out = _git("ls-files", "--cached", "--others", "--exclude-standard", DIRNAME)
    assert rc == 0, rc
    got = {p.replace("\\", "/") for p in out.split()}
    must = {
        f"{DIRNAME}/exams.json",
        f"{DIRNAME}/school_exam.jsonl",
        f"{DIRNAME}/grade.py",
        f"{DIRNAME}/STATUS.md",
        f"{DIRNAME}/README.md",
        # ⚠️ 污染分档：没有它，`/171` 就把「会算」和「背得牢」混成一个数 ——
        #    171 道可判题里有 55 道题面就在训练语料里。
        f"{DIRNAME}/contamination.json",
        f"{DIRNAME}/check_contamination.py",
        f"{DIRNAME}/producers/_eval_sft250m.py",
        f"{DIRNAME}/producers/_score_exam.py",
        f"{DIRNAME}/producers/chentools.py",
    }
    missing = sorted(must - got)
    assert not missing, (
        "这些文件 git 看不见（既没入库，也不在待入库列表里）：\n  "
        + "\n  ".join(missing)
    )


def test_grade_re_derives_every_arm():
    """跑复算脚本（进程内）。它自己会对每个臂逐个断言，抛异常就是产物不可信。"""
    buf = io.StringIO()
    ns = {"__name__": "__main__", "__file__": str(GRADE)}
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(GRADE.read_text(encoding="utf-8"), str(GRADE), "exec"), ns)
    except SystemExit as e:                      # grade.py 用 raise SystemExit(main())
        code = e.code or 0
    out = buf.getvalue()
    assert code == 0, (
        "grade.py 失败 —— 产物与它自带的分数对不上：\n" + out[-4000:]
    )
    assert "26/26 arms" in out, f"复算没覆盖全部臂：\n{out[-2000:]}"
    assert "control" in out, f"小学卷那把尺子没跑到：\n{out[-2000:]}"
    # 两个口径必须都出现，并且不许它偷偷只报一个
    assert "all-groups" in out and "main-only" in out, out[-2000:]
    assert "DISAGREE" in out, (
        "两个计分口径（含诊断阶梯 /171 ↔ 剔除阶梯 /57）现在排名一致了？\n"
        "那说明产物或判据被改过 —— 这条正是发现「XL 差 14 分」是口径问题的那个守卫。\n"
        + out[-2000:]
    )


def test_exams_json_keeps_raw_output_not_just_scores():
    """只存分数的话，读者仍然只能信我 —— 必须存每个臂对每道题的**原始输出**。"""
    raw = EXAMS.read_bytes()
    assert hashlib.md5(raw).hexdigest() == EXAMS_MD5, (
        "exams.json 变了。如果这是有意的，请更新本文件顶部的 EXAMS_MD5 —— "
        "但先确认 grade.py 仍然全绿。"
    )
    d = json.loads(raw.decode("utf-8"))
    assert d["n_questions"] == 300 and d["n_gradable"] == 171, (
        d["n_questions"], d["n_gradable"])
    assert len(d["arms"]) >= 26, len(d["arms"])
    for arm, body in d["arms"].items():
        assert len(body["outs"]) == 300, f"{arm}: {len(body['outs'])} outs"
        assert all(isinstance(o, str) for o in body["outs"]), arm
    # 至少有一个臂的输出是真话而不是占位符
    joined = "".join(d["arms"]["r22L"]["outs"])
    assert len(joined) > 5000, len(joined)
