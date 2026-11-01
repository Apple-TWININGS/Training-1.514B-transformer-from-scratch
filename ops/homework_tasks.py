# -*- coding: utf-8 -*-
"""**交作业**型任务：给模型一道完整作业，收它交上来的文件，再看它交得像不像作业。

和"函数题/项目题"的区别：作业要**交代完整**——能跑 + 有说明（README 或注释）+ 边界处理。
四道作业（由浅到深）：
    作业1  待办清单 CLI（要能跑）
    作业2  单文件记事网页（HTML+CSS+JS，要能打开就用）
    作业3  CSV 统计脚本（要处理异常输入）
    作业4  200 字实现说明（写给你同学看的，不是写给我看的）

用法：
    python ops/homework_tasks.py                 # 写任务表
    （GPU 机）python ops/homework_run.py --ckpt ... --tag ... --outdir ...
    python ops/homework_grade.py                 # 本地判分 + 出报告
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "docs/bench/homework_tasks.json"

TASKS = [
    {
        "id": "hw1",
        "title": "待办清单 CLI",
        "file": "todo.py",
        "prompt": ("作业1：用 Python 写 todo.py。从标准输入循环读命令："
                   "`add 内容` / `list` / `done 序号` / `quit`。"
                   "list 每行输出 `序号. 内容`，已完成的加 ` [done]`。 "
                   "要求：代码开头写两行注释说明怎么用；空输入不要崩。只输出代码。"),
        "check": {
            "run": "printf 'add 买菜\\nlist\\ndone 1\\nlist\\nquit\\n' | python {path}",
            "expect": ["1. 买菜", "1. 买菜 [done]"],
        },
    },
    {
        "id": "hw2",
        "title": "单文件记事网页",
        "file": "note.html",
        "prompt": ("作业2：写一个单文件 note.html：一个输入框 + 一个按钮，点按钮把内容加到下面列表，"
                   "刷新后还在（用 localStorage）。要有基本样式和一句标题。只输出 HTML 代码。"),
        "check": {"contains": ["<html", "localStorage", "<script", "<input"], "min_lines": 20},
    },
    {
        "id": "hw3",
        "title": "CSV 统计（要处理异常）",
        "file": "stats.py",
        "prompt": ("作业3：写 stats.py。读标准输入 CSV（第一行为表头），对每个数值列输出 "
                   "`列名: 平均=..., 最大=...`（两位小数）。遇到非数字单元格就跳过该行；"
                   "没有数值列时输出 `没有数值列`。只输出代码。"),
        "check": {
            "run": "printf 'a,b\\n1,x\\n2,5\\n' | python {path}",
            "expect": ["a: 平均=1.50, 最大=2"],
        },
    },
    {
        "id": "hw4",
        "title": "200 字实现说明",
        "file": "README.txt",
        "prompt": ("作业4：用 180-220 字写一段实现说明，讲你上面那个 todo.py 是怎么想的："
                   "数据结构、怎么处理 done、哪里容易出错。写给同学看，不要写给我看。"),
        "check": {"len_min": 150, "len_max": 260, "must_any": ["列表", "字典", "序号", "判断"]},
    },
]


def main() -> int:
    OUT.write_text(json.dumps(TASKS, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT.relative_to(R)} · {len(TASKS)} 道作业")
    for t in TASKS:
        print(f"  {t['id']} {t['title']} → {t['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
