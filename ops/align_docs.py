# -*- coding: utf-8 -*-
"""把仓库里的 MD **对齐到同一套事实**（不改历史记录，只立"事实基线"并把口径写清楚）。

原则：
    1. **历史快照不动**（带日期的更新块、旧实验报告、旧台账 —— 它们记录的是当时的事实）；
    2. 新建 `docs/事实基线与口径.md` 作为唯一事实源（题数/维数/语料/最好成绩/权重位置）；
    3. 在 README 顶部插一个**指针块**，先把数字纠正过来，读者不会被 40KB 里的旧段落误导；
    4. 语料配比表按当前 manifest（22.78B）重算，旧文件标注"已过时"而不是删掉。
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

R = pathlib.Path(__file__).resolve().parent.parent

FACTS = """# 事实基线与口径（唯一事实源）

> 2026-10-21 11:00 起，**任何文档里的数字与这张表冲突时，以本表为准**。
> 各文档里带日期的"更新块"是**当时的历史快照**，不回溯改写。

## 一、评测（尺子）

| 项 | 当前值 |
|---|---|
| 期中卷 | `bench200.json` 300 题 → 排除训练过的 81 题 = **219 题** |
| 期末卷 | `bench_final.json` **118 题**（与所有训练集零重合） |
| 统一卷 | `bench_unified.json` = 219 + 118 = **337 题**（判据 `MERGE` 归并成 **9 维**） |
| 判据 | v2：关键词组全中 + `len_min` + `not_name`；代码题另加净化闸（剥注释/字符串后禁中文、括号配对） |
| 榜单 | `docs/bench/排行榜.json` 三个键：`midterm` / `final` / `unified`（网页 `/board` 可切换） |

## 二、当前最好成绩（维度等权）

| 卷 | 最好臂 | 分数 |
|---|---|---:|
| 期末 118 | **`M500L_S2`**（500M） | **28.0%** |
| 期中 219 | `qwen08base`（0.8B 外部） | 52.9%；我们最好 `M500L_S8` 25.6% |
| 统一卷 337 | `qwen08base` 44.8% / 我们最好 `L6`（老 336M）28.5%、`M500L_S8` 24.7% |

> 同桶对照（S2–S8）：500M 期末平均 **+6.5 分**、期中 **+1.0 分**（见 `docs/三代对照-老336-新336-500M.md`）。

## 三、模型与权重

| 模型 | 参数量 | 预训练量 | 状态 |
|---|---:|---:|---|
| 老 336M（`xl336m`/`v4xl`） | 336M | ~6B | 历史线，`L1–L8`/`N9A/B` 等臂 |
| 新 336M（`N336`） | 337,694,720 | 6.0B | 已完成（val 2.2450，45.3h） |
| 500M legacy（`M500L`） | 509,678,080 | 10B | 已完成（val 2.2042） |
| 500M modern（`M500`） | ~509M | 20B | 训练中（86% → 预计 10-21 深夜） |
| 1B（计划） | 1.126B（22 层） | 20B | 待启动 |

权重都在 **`checkpoints/`**（项目内）：`n336/`（latest/S/S5/S6/S7 + 重造中的 S2/S3/S4/S8）、`m500l/`。

## 四、语料

| 项 | 当前值 |
|---|---|
| `corpus-65k` | **22.775B token · 40 个 profile** |
| 主要板块 | 中文 7.00B · 代码 ≈6.9B · 英文 2.71B · 叙事 1.16B · 数学 0.62B · 工具 0.18B · 其余（新闻/技术/法律/医学/QA）≈2.1B |
| 25B 目标 | 差约 2.2B，卡在 HF gated 数据集（`the-stack-v2`/`starcoderdata` 需审批）与网络限速 |

## 五、工具与约定

- 关机：`ops/temp_box_finish.py` 四道闸，`nma1b` 标了 `never_shutdown`（代码层面关不掉）；
- 训练完**自动拉权重**：`ops/round_runner.py` / `ops/pull_when_ready.py`；
- 盯梢：`ops/watch_status.py` 每 10 分钟写 `docs/无人值守-日志.md`；任务清单 `docs/待办-当前任务.md`；
- 用户规则：**不许擅自删文件**、权重放项目内、临时盒子跑完就关机、我插话时 1–2 句回复。
"""


def write_facts() -> None:
    p = R / "docs" / "事实基线与口径.md"
    p.write_text(FACTS, encoding="utf-8")
    print(f"→ {p.relative_to(R)}")


def patch_readme() -> None:
    p = R / "README.md"
    t = p.read_text(encoding="utf-8")
    marker = "## 事实基线（2026-10-21 11:00）"
    if marker in t:
        print("README 已有基线块，跳过")
        return
    block = """## 事实基线（2026-10-21 11:00）

> **先看这段，再看下面的历史记录。** 下面带日期的更新块是当时的快照，不回溯改写。
> 完整事实源：[docs/事实基线与口径.md](docs/事实基线与口径.md)

| 项 | 当前值 |
|---|---|
| 评测卷 | 期中 **219**（300 减训练过的 81）+ 期末 **118** = 统一卷 **337 题 / 9 维** |
| 最好成绩 | 期末 **`M500L_S2` 28.0%**（500M）；期中我们最好 `M500L_S8` 25.6% |
| 同桶对照 | 500M 比新 336M：期末平均 **+6.5 分**，期中 **+1.0 分** |
| 语料 | `corpus-65k` **22.775B token / 40 profile**（25B 卡在 gated 数据集） |
| 500M 主实验 | `M500`（modern + Muon）训练中，86% → 预计 10-21 深夜完成 |
| 1B | 规格已定：1.126B（22 层）· 20B token · 2×A800 ≈ 7.8 天 |

"""
    lines = t.splitlines()
    idx = next((i for i, l in enumerate(lines) if l.startswith("# ")), 0)
    #: 插在标题 + 首段之后（跳过紧跟标题的连续正文行）
    j = idx + 1
    while j < len(lines) and (lines[j].strip() == "" or not lines[j].startswith("#")):
        j += 1
        if j - idx > 6:
            break
    lines[j:j] = block.splitlines()
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("README 顶部插入事实基线块")


def regen_mix_table() -> None:
    subprocess.run([sys.executable, str(R / "ops" / "recipes" / "_make_mix_table.py")], cwd=str(R))
    old = R / "docs" / "gpu-training" / "语料配比-19.4B.md"
    if old.is_file():
        t = old.read_text(encoding="utf-8")
        if "已过时" not in t:
            old.write_text("> ⚠️ **已过时**：语料已增至 22.775B / 40 profile，"
                           "现行版本见 [语料配比表.md](语料配比表.md)。本文件保留为 19.4B 时的历史快照。\n\n" + t,
                           encoding="utf-8")
            print("旧语料配比表已标注过时")
    src = R / "docs" / "gpu-training" / "语料配比-19.4B.md"
    new = R / "docs" / "gpu-training" / "语料配比表.md"
    if src.is_file():
        new.write_text(src.read_text(encoding="utf-8").replace(
            "# 语料配比表（19.40B，含每题 epochs）", "# 语料配比表（现行 · 含每路 epochs）"), encoding="utf-8")
        print(f"→ {new.relative_to(R)}（现行配比表）")


def patch_bench_readme() -> None:
    p = R / "docs" / "bench" / "README.md"
    if not p.is_file():
        return
    t = p.read_text(encoding="utf-8")
    if "337" in t:
        print("bench/README 已更新")
        return
    note = ("> ⚠️ **口径已更新（2026-10-21）**：评测台现在是 **337 题 / 9 维**"
            "（期中 219 已排除训练过的 81 题 + 期末 118），下面提到的「300 题 / 12 维」是历史口径。\n"
            "> 事实源见 [../事实基线与口径.md](../事实基线与口径.md)。\n\n")
    p.write_text(note + t, encoding="utf-8")
    print("docs/bench/README 顶部加了口径说明")


def main() -> int:
    write_facts()
    patch_readme()
    regen_mix_table()
    patch_bench_readme()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
