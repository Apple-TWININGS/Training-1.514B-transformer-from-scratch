# -*- coding: utf-8 -*-
"""README（中英）去掉 610 榜与相关叙述，保留训练曲线与「说话/书信」子表。"""
from __future__ import annotations

import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]

EN = """## Status — 2026-11-23 21:00 (**current**)

**Pretraining (box 002):** step **157,980 / 183,105 = 86.3%**, **31.1B tokens**, **21.5k tok/s**,
loss 2.73 (en_other bucket), zero alerts, **81GB** disk free. The 93% annealing point is step
**170,288** — about 12,300 steps (~31 h).

**SFT (box 021):** **V10 is training** (started 19:10) on the 86% snapshot: the v8_15 recipe
(no code_exec duplication) + 2,180 remediation rows (letters 300, creative 480, anti-hallucination
600, format 300, safety 200, empathy 300) + english ×2 + tool 5k → 344,413 rows, 29,893 packed steps,
ETA ≈ 23:20, then chat-37 / letter-30 / suite evals run automatically.

**Two small behavioural rulers (not benchmark scores).** See the next section — they are the ones
that actually track "does it talk like a person".

**The 610-item benchmark has been retired** (2026-11-23): items, answer keys, boards and every
judging artefact now live in `docs/_archive-610-20261123/`. Why: three rubrics (regex, 0/1,
partial-credit) disagreed by 10+ points on the same answers, so the column was measuring the judge
rather than the model, and none of it tracked conversational quality.

"""

ZH = """## 2026-11-23 21:00 状态（**最新**）

**预训练（002）**：step **157,980 / 183,105 = 86.3%**，已看 **31.1B token**，**21.5k tok/s**，
loss 2.73（en_other 桶），告警 0，磁盘 **81GB 空闲**。距 93% 退火点（step 170,288）约 12,300 步 ≈ 31 小时。

**SFT（021）**：**V10 正在训**（19:10 起，86% 快照）。配方 = v8_15（code_exec 不再 ×2）+ 2,180 条补课
（书信 300 / 创作 480 / 抗幻觉 600 / 格式 300 / 安全 200 / 共情 300）+ english ×2 + tool 5k，
共 344,413 条、29,893 打包步，预计 **23:20** 训完，随后自动跑说话 37 / 书信 30 / 评测。

**两把真正管“像不像人”的小尺子**见下一节；它们才是跟「说话得体」直接相关的指标。

**610 题这套东西已退役**（2026-11-23）：题目、答案键、榜单和全部判分产物都移到了
`docs/_archive-610-20261123/`。原因：三套判据（regex / 0-1 / 带 0.5）在同一批答卷上互相差 10 分以上，
那一列量的是裁判而不是模型，而且它跟对话质量根本不对应。

"""


def main() -> int:
    # 英文版
    p = ROOT / "README.md"
    t = p.read_text(encoding="utf-8")
    a = t.index("## Status — ")
    b = t.index("## Speech & letters")
    t = t[:a] + EN + t[b:]
    # 图 3（610 阶梯）已归档，改成单图
    t = t.replace(
        "| ![](training_throughput.png) | ![](sft_ladder.png) |\n|---|---|\n"
        "| **Fig 2 — throughput.** Flat around 20k tok/s on 2×A800; the step near 148k is a restart. | "
        "**Fig 3 — SFT ladder, full view.** Left: 610 score with base % and data size × epochs. Middle: all 12 dimension **counts of passed items** (totals on the header). Right: what the training data actually contains (red = the block behind the low score), the delta versus the previous version, and the next change. |",
        "| ![](training_throughput.png) |\n|---|\n"
        "| **Fig 2 — throughput.** Flat around 20k tok/s on 2×A800; the step near 148k is a restart. "
        "(The former Fig 3, an SFT ladder built on 610 scores, moved to `docs/_archive-610-20261123/`.) |")
    t = t.replace(
        "| **Cross-model eval** | **610 items, two rulers: regex v5.6 best self-built 233/610 (v8.15); "
        "strict re-judge best self-built 194/610 (v8.14, 31.8%)**. Qwen3-1.7B reaches 460 (75.3%) under the same strict judge. |",
        "| **Behavioural eval** | **Chat 37 (empathy / off-topic / robotic phrasing / orality) + Letters 30 (structural)**; "
        "the 610-item benchmark is retired (see `docs/_archive-610-20261123/`) |")
    p.write_text(t, encoding="utf-8")

    # 中文版
    pz = ROOT / "README.zh.md"
    tz = pz.read_text(encoding="utf-8")
    a = tz.index("## 2026-11-23 17:00 状态")
    b = tz.index("## 说话 37 + 书信 30")
    tz = tz[:a] + ZH + tz[b:]
    tz = tz.replace(
        "| ![](training_throughput.png) | ![](sft_ladder.png) |\n|---|---|\n",
        "| ![](training_throughput.png) |\n|---|\n")
    pz.write_text(tz, encoding="utf-8")
    print("README.md / README.zh.md 已去掉 610 榜")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
