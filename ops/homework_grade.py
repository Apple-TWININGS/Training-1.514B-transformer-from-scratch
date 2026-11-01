# -*- coding: utf-8 -*-
"""交作业判分 v2：先把作业拆开（去掉 ``` 包装和讲解段），再执行。

公平性：模型常把代码包在 ``` 里、后面跟一段中文讲解；直接当 .py 跑必然语法错误。
那是包装问题，不是能力问题。所以判两次：
    原始交付 能不能跑    vs    拆开后 能不能跑
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess

R = pathlib.Path(__file__).resolve().parent.parent
HW = R / "docs/bench/homework"
TASKS = {t["id"]: t for t in
         json.loads((R / "docs/bench/homework_tasks.json").read_text(encoding="utf-8"))}
OUT = R / "docs/bench/交作业-评分报告.md"
ARMS = ["qwen15b", "qwen08base", "M500L_S11", "M500L_REPAIR", "M500L_S10", "hunyuan-05b"]


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|html|javascript|js)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    lines, out = text.splitlines(), []
    for ln in lines:
        s = ln.strip()
        if out and s and not re.search(r"[=(){}<>#:\"'\[\]]", s) and re.search(r"[\u4e00-\u9fff]", s):
            break
        out.append(ln)
    return "\n".join(out)


def run_task(task: dict, path: pathlib.Path, code_only: bool):
    chk = task["check"]
    target = path
    if code_only:
        target = path.with_suffix(path.suffix + ".clean")
        target.write_text(extract_code(path.read_text(encoding="utf-8", errors="ignore")),
                          encoding="utf-8")
    text = target.read_text(encoding="utf-8", errors="ignore")
    if "run" in chk:
        cmd = chk["run"].replace("{path}", str(target))
        try:
            p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=25)
        except subprocess.TimeoutExpired:
            return False, "执行超时"
        out = (p.stdout or "") + (p.stderr or "")
        miss = [e for e in chk["expect"] if e not in out]
        if miss:
            err = [l for l in out.splitlines() if "Error" in l]
            return False, "缺输出：" + " / ".join(miss) + (("；" + err[0][:50]) if err else "")
        return True, "输出正确"
    if "contains" in chk:
        miss = [c for c in chk["contains"] if c not in text]
        if text.count("\n") + 1 < chk.get("min_lines", 1):
            miss.append("行数不足")
        return (not miss), ("缺：" + " / ".join(miss) if miss else "元素齐全")
    if "len_min" in chk:
        n = len(re.sub(r"\s+", "", text))
        return (chk["len_min"] <= n <= chk["len_max"]), ("%d 字" % n)
    return False, "没有判据"


def main() -> int:
    L = ["# 交作业 · 评分报告（拆开包装后真的执行）", "",
         "> 每份作业判两次：**原始交付**能不能跑；**取出代码块后**能不能跑。",
         "> 后者衡量能力，前者衡量交作业的规矩。", ""]
    raw_tbl, clean_tbl = {}, {}
    for arm in ARMS:
        d = HW / arm
        if not d.is_dir():
            continue
        r_row, c_row = [], []
        for tid, t in TASKS.items():
            f = d / t["file"]
            if not f.is_file():
                r_row.append((tid, False, "缺文件"))
                c_row.append((tid, False, "缺文件"))
                continue
            ok0, w0 = run_task(t, f, code_only=False)
            ok1, w1 = run_task(t, f, code_only=True)
            r_row.append((tid, ok0, w0))
            c_row.append((tid, ok1, w1))
        raw_tbl[arm], clean_tbl[arm] = r_row, c_row

    L += ["## 一、两列总分", "", "| 模型 | 原始交付 | 拆开后 | 拆开后过了哪几项 |",
          "|---|---:|---:|---|"]
    for arm in raw_tbl:
        r = sum(1 for _, ok, _ in raw_tbl[arm] if ok)
        c = sum(1 for _, ok, _ in clean_tbl[arm] if ok)
        passed = [tid for tid, ok, _ in clean_tbl[arm] if ok]
        L.append("| `%s` | %d/4 | **%d/4** | %s |" % (arm, r, c, "、".join(passed) or "-"))
    L.append("")

    L += ["## 二、逐项（拆开后）", ""]
    for tid, t in TASKS.items():
        L += ["### %s · %s" % (tid, t["title"]), "", "| 模型 | 结果 | 说明 |", "|---|---|---|"]
        for arm in clean_tbl:
            r = next(x for x in clean_tbl[arm] if x[0] == tid)
            L.append("| `%s` | %s | %s |" % (arm, "OK" if r[1] else "X",
                                             str(r[2])[:100].replace("|", "/")))
        L.append("")

    L += ["## 三、看几份真交上来的东西", ""]
    for arm, fname in (("qwen15b", "todo.py"), ("qwen15b", "note.html"),
                       ("qwen08base", "todo.py"), ("M500L_S11", "todo.py")):
        f = HW / arm / fname
        if f.is_file():
            txt = f.read_text(encoding="utf-8", errors="ignore")
            L += ["**`%s` / %s**（%d 字）" % (arm, fname, len(txt)), "```", txt[:700], "```", ""]

    L += ["## 四、读法", "",
          "1. 包装：1.5B 会用代码块包住代码、后面写讲解；我们的臂不包装，但代码本身不完整。",
          "2. 可运行性：拆开后 1.5B 的 todo.py 仍跑不起来——它调用了 add_task/list_tasks/done_task "
          "三个从未定义的函数，属于看起来完整、实则交不出成品。",
          "3. 网页题是唯一两家都过的（单文件 HTML 门槛低于带交互循环的 CLI）。",
          "4. 作业这一档，差距不在语法，而在把作业拆成可运行结构的能力。"]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("-> " + str(OUT.relative_to(R)))
    for arm in raw_tbl:
        print("  %-14s 原始 %d/4 · 拆开 %d/4" % (
            arm, sum(1 for _, ok, _ in raw_tbl[arm] if ok),
            sum(1 for _, ok, _ in clean_tbl[arm] if ok)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
