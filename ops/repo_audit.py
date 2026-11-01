# -*- coding: utf-8 -*-
"""仓库体检：把「过期 / 重复 / 不该进库」的东西扫出来，**只出清单，不删**。

用户要求："删之前进行汇报我决策"。所以这个脚本的产出是一份可审阅的清单：
    docs/仓库清理-建议清单.md

分类：
    A. 一次性调试脚本（`ops/_tmp_*`、`ops/_fix_*`、`ops/_diag_*` 里已完成的）
    B. 重复文件（同名不同目录 / 内容高度相似）
    C. 生成物误入仓库（jsonl / 大 json / 日志）
    D. 文档过期（与事实基线冲突的关键词）
    E. 孤儿文件（README/文档里从没被引用）
"""
from __future__ import annotations

import collections
import hashlib
import pathlib
import re
import subprocess

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "docs" / "仓库清理-建议清单.md"
SKIP = {".git", "node_modules", ".venv", "__pycache__", "corpus", "checkpoints"}


def git_files() -> list[pathlib.Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=str(R), capture_output=True, text=True).stdout
        return [R / l for l in out.splitlines() if l.strip()]
    except Exception:                                       # noqa: BLE001
        return [p for p in R.rglob("*") if p.is_file() and not (SKIP & set(p.parts))]


def main() -> int:
    files = [p for p in git_files() if p.is_file() and not (SKIP & set(p.relative_to(R).parts))]

    # ---- A 一次性脚本
    tmp = [p for p in files if p.name.startswith(("_tmp_", "_fix_", "_drop_", "_gen_", "_make_")) and p.suffix == ".py"]
    # ---- B 重复（同内容 hash）
    by_hash = collections.defaultdict(list)
    for p in files:
        if p.stat().st_size < 400:
            continue
        by_hash[hashlib.sha256(p.read_bytes()).hexdigest()].append(p)
    dups = {h: ps for h, ps in by_hash.items() if len(ps) > 1}
    # ---- C 生成物/大文件
    big = sorted((p for p in files if p.stat().st_size > 2_000_000),
                 key=lambda p: -p.stat().st_size)
    artifacts = [p for p in files if p.suffix in {".jsonl", ".log"} or
                 (p.suffix == ".json" and p.stat().st_size > 1_000_000)]
    # ---- D 文档过期
    stale_pat = {"题数 300": r"300\s*题", "12 维": r"12\s*维", "语料 19.4B": r"19\.4B|19\.40B",
                 "25B": r"25B", "旧最好 15.0%": r"15\.0%"}
    stale = []
    for p in files:
        if p.suffix != ".md":
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        hits = [(n, len(re.findall(pat, t))) for n, pat in stale_pat.items() if re.search(pat, t)]
        if hits:
            stale.append((p, hits))
    # ---- E 孤儿：被别的文档/代码提到过吗
    text_all = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                         for p in files if p.suffix in {".md", ".py"} and p.stat().st_size < 400_000)
    orphans = [p for p in files
               if not p.name.startswith("_") and p.suffix in {".md", ".py"}
               and text_all.count(p.name) <= 1]

    L = ["# 仓库清理建议清单（**只列建议，未删除**）", "",
         f"> 扫了 {len(files)} 个受版本控制的文件。**等你决策后我才动手。**", "",
         "## A. 一次性脚本（建议删或移到 `ops/_once/`）", "",
         f"共 {len(tmp)} 个：", ""]
    for p in sorted(tmp):
        L.append(f"- `{p.relative_to(R).as_posix()}` · {p.stat().st_size//1024} KB")
    L += ["", "## B. 完全重复的文件（同 sha256）", ""]
    for h, ps in dups.items():
        names = "、".join(f"`{q.relative_to(R).as_posix()}`" for q in ps)
        L.append(f"- {names}（{ps[0].stat().st_size//1024} KB）")
    if not dups:
        L.append("（无）")
    L += ["", "## C. 生成物 / 大文件（建议 gitignore 或移出）", ""]
    for p in big[:25]:
        L.append(f"- `{p.relative_to(R).as_posix()}` · {p.stat().st_size/1e6:.1f} MB")
    L += ["", f"> 其中 jsonl/log 类 {len(artifacts)} 个（评测原始输出，可考虑只留最新的）。", ""]
    L += ["", "## D. 文档里的过期表述（按文件）", ""]
    for p, hits in sorted(stale, key=lambda x: -sum(n for _, n in x[1]))[:20]:
        L.append(f"- `{p.relative_to(R).as_posix()}`：" + " · ".join(f"{n}×{c}" for n, c in hits))
    L += ["", "## E. 疑似孤儿（README/文档里没被引用过）", ""]
    for p in sorted(orphans)[:30]:
        L.append(f"- `{p.relative_to(R).as_posix()}`")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"→ {OUT.relative_to(R)}")
    print(f"A 一次性脚本 {len(tmp)} · B 重复 {len(dups)} 组 · C >2MB {len(big)} 个 · "
          f"D 过期文档 {len(stale)} 份 · E 孤儿 {len(orphans)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
