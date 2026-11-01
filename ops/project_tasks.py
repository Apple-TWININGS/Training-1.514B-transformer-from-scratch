# -*- coding: utf-8 -*-
"""**真实项目题**：不是"写个函数"，而是让模型交出一份能跑的小程序，我们再真的执行它。

为什么这么做：函数题只看片段对不对；项目题要它自己决定结构、处理输入、处理错误。
判据不靠关键词：**能不能跑起来 + 输出对不对**（我们本地执行，看退出码和 stdout）。

用法（当时）：
    python ops/project_tasks.py --list                 # 看题目
    （GPU 机上）python ops/project_run.py ...          # 生成
    python ops/project_grade.py                        # 本地执行并判分
⚠️ 2026-10-29 核：`project_run.py` / `project_grade.py` 已经不在仓库里（全仓搜不到），
这两行是历史用法；本脚本现在只负责出题（写到 `OUT`），`OUT` 本身也没在盘上。
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "docs/bench/project_tasks.json"

TASKS = [
    {
        "id": 1,
        "title": "命令行待办清单",
        "spec": ("写一个 Python 程序 todo.py：从标准输入反复读命令，支持 "
                 "`add 内容`、`list`、`done 序号`、`quit`。数据存内存即可。"
                 "list 时每行输出 `序号. 内容`，已完成的在后面加 ` [done]`。只输出代码。"),
        "run": "printf 'add 买菜\\nadd 写代码\\nlist\\ndone 1\\nlist\\nquit\\n' | python {path}",
        "expect": ["1. 买菜", "2. 写代码", "1. 买菜 [done]"],
    },
    {
        "id": 2,
        "title": "CSV 列统计",
        "spec": ("写一个 Python 程序 stats.py：读标准输入里的 CSV（第一行表头），"
                 "对每个数值列输出 `列名: 平均=..., 最大=...`，保留两位小数。只输出代码。"),
        "run": "printf 'a,b\\n1,10\\n2,20\\n3,30\\n' | python {path}",
        "expect": ["a: 平均=2.00, 最大=3", "b: 平均=20.00, 最大=30"],
    },
    {
        "id": 3,
        "title": "文本去重工具",
        "spec": ("写一个 Python 程序 dedupe.py：从标准输入读多行文本，"
                 "去掉重复行（保留第一次出现），保持原顺序输出。只输出代码。"),
        "run": "printf 'a\\nb\\na\\nc\\nb\\n' | python {path}",
        "expect": ["a", "b", "c"],
    },
    {
        "id": 4,
        "title": "猜数字游戏（自动跑）",
        "spec": ("写一个 Python 程序 guess.py：预置答案 42，从标准输入读若干整数，"
                 "每个输出 `大了`/`小了`/`对了`，猜中后退出。只输出代码。"),
        "run": "printf '10\\n60\\n42\\n' | python {path}",
        "expect": ["小了", "大了", "对了"],
    },
    {
        "id": 5,
        "title": "日志按级别计数",
        "spec": ("写一个 Python 程序 logcount.py：从标准输入读日志行，格式 `LEVEL message`，"
                 "输出每个 LEVEL 出现次数，按次数从多到少。只输出代码。"),
        "run": "printf 'INFO a\\nERROR b\\nINFO c\\nERROR d\\nINFO e\\n' | python {path}",
        "expect": ["INFO: 3", "ERROR: 2"],
    },
    {
        "id": 6,
        "title": "简易 HTTP 服务（单文件）",
        "spec": ("写一个 Python 程序 server.py：用标准库起一个 HTTP 服务监听 8765，"
                 "GET / 返回 `ok`，GET /time 返回当前时间字符串。只输出代码。"),
        "run": "python {path}& sleep 1; curl -s localhost:8765/ ; curl -s localhost:8765/time; kill %1",
        "expect": ["ok"],
    },
]


def main() -> int:
    import sys
    if "--list" in sys.argv:
        for t in TASKS:
            print(f"[{t['id']}] {t['title']}\n    {t['spec'][:90]}…")
        return 0
    OUT.write_text(json.dumps(TASKS, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT.relative_to(R)} · {len(TASKS)} 个真实项目题")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
