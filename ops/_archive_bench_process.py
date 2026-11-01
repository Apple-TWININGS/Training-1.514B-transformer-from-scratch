# -*- coding: utf-8 -*-
"""把 `docs/bench` 里的**过程记录**挪到 `docs/archive/bench-过程/`，并修好所有引用。

为什么挪：`docs/bench/` 现在把"结论/台账"和"某一轮的原始过程"混在一个目录里，
读者（和 INDEX）只能靠标注区分。分开之后：
    docs/bench/    = 结论 + 台账 + 判据 + 复现入口
    docs/archive/  = 过程记录（每轮的原始记录、一次性实验、已被取代的旧表）

⚠️ 挪文件必然扯断链接，所以本脚本顺带做三件事：
    1. `git mv`（保留历史）
    2. 每个被挪走的文件头部加一行"这是过程记录，结论见 …"
    3. 全仓库扫描引用，把 `docs/bench/X.md` / `./X.md` 改到新位置

用法：python ops/_archive_bench_process.py [--apply]
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "bench"
DST = ROOT / "docs" / "archive" / "bench-过程"

MOVE = [
    ("补课第1轮-L1.md", "补课四轮总账.md"),
    ("补课第2轮-L2.md", "补课四轮总账.md"),
    ("补课前基线-六桶抽样.md", "补课四轮总账.md"),
    ("实验-情商题是不是嫌题长.md", "pilot200-结果.md"),
    ("人工复核-qw-vs-v16.md", "排行榜.md"),
    ("两种总分-四模型.md", "排行榜.md"),
    ("最终表-六模型.md", "排行榜.md"),
]


def main() -> int:
    apply = "--apply" in sys.argv
    if not apply:
        for name, _ in MOVE:
            print(("有" if (SRC / name).is_file() else "无") + f"  {name}")
        print("\n（预览模式；加 --apply 真正执行）")
        return 0

    DST.mkdir(parents=True, exist_ok=True)
    moved = []
    for name, conclusion in MOVE:
        src = SRC / name
        if not src.is_file():
            print(f"跳过（不存在）{name}")
            continue
        dst = DST / name
        subprocess.run(["git", "mv", str(src), str(dst)], cwd=ROOT, check=True,
                       capture_output=True, text=True)
        text = dst.read_text(encoding="utf-8")
        header = (f"> 📦 **这是过程记录**（原始那一轮的数），结论已并入 "
                  f"[`docs/bench/{conclusion}`](../../bench/{conclusion})。保留只为可追溯。\n\n")
        if "这是过程记录" not in text:
            dst.write_text(header + text, encoding="utf-8")
        moved.append(name)
        print(f"→ docs/archive/bench-过程/{name}")

    #: 修引用：只改 md，且只改指向这些文件名的地方
    fixed = 0
    for p in ROOT.rglob("*.md"):
        if ".git" in p.parts or p.parts[:2] == (".venv",):
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        orig = t
        for name in moved:
            t = t.replace(f"docs/bench/{name}", f"docs/archive/bench-过程/{name}")
            t = t.replace(f"(./{name})", f"(../archive/bench-过程/{name})")
            t = t.replace(f"]({name})", f"](../archive/bench-过程/{name})")
        if t != orig:
            p.write_text(t, encoding="utf-8")
            fixed += 1
    print(f"\n挪走 {len(moved)} 份，改了 {fixed} 个文件的引用")

    #: 断链自检：docs 下每个相对链接是否都能解析
    broken = []
    for p in ROOT.rglob("*.md"):
        if ".git" in p.parts or "archive" in p.parts:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        for m in __import__("re").finditer(r"\]\(([^)#]+?\.(?:md|json|jsonl|png))\)", t):
            target = m.group(1)
            if target.startswith("http"):
                continue
            q = (p.parent / target).resolve()
            if not q.exists():
                broken.append(f"{p.relative_to(ROOT)} → {target}")
    print(f"断链 {len(broken)} 条" + ("：" if broken else "（无）"))
    for b in broken[:15]:
        print("   ", b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
