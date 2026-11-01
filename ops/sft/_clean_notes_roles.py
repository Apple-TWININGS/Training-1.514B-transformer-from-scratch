#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""清理 `sft_notes*` 里的「对话记录式题面」与「夜神月」。

用户 2026-10-31 两处反馈
-----------------------
1. `讲讲 [1. 🎓 导师]`、`讲讲 [2. ✏️ 我的作答]` —— 这是**聊天记录的说话人标签**，不是知识点；
2. notes 里混进了 `夜神月`（人设角色名），知识桶不该出现。

判定
----
* 题面标题命中说话人/角色/编号标签（导师/我的作答/学员/助手/延伸/导学/第N组/纯数字+emoji）→ **删**；
* 题面或答案含 `夜神月` → **删**（notes 三个桶都清）；
* 其余保留。

产物：就地覆盖 `docs/sft/buckets_final4/sft_notes*.jsonl` + 报告。
"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path("docs/sft/buckets_final4")
REPORT = pathlib.Path("docs/sft/_notes_prompt_fix.md")

ROLE = re.compile(r"导师|我的作答|学员|助手|系统|延伸|导学|练习答案|作答|对话|聊天记录")
NUM_EMOJI = re.compile(r"^\s*\d+\s*[.、]\s*[^\w\u4e00-\u9fff]*\s*(导师|我的作答|学员|助手)")
NAME = "夜神月"


def main() -> int:
    stats = []
    for name in ("sft_notes", "sft_notes_html", "sft_notes_bili"):
        p = D / f"{name}.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept, drop_role, drop_name = [], 0, 0
        for r in rows:
            q, a = str(r.get("prompt") or ""), str(r.get("answer") or "")
            if NAME in q or NAME in a:
                drop_name += 1
                continue
            m = re.search(r"讲讲[「\[]([^」\]]+)[」\]]", q)
            if m:
                title = m.group(1).strip()
                if ROLE.search(title) or NUM_EMOJI.match(title):
                    drop_role += 1
                    continue
            kept.append(r)
        with open(p, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.append((name, len(rows), len(kept), drop_role, drop_name))
        print(f"  {name:<18}{len(rows):>6,} → {len(kept):>6,}"
              f"（删说话人标签 {drop_role}，删含夜神月 {drop_name}）")

    lines = ["# notes 清理（2026-10-31）", "",
             "用户指出两处：`讲讲 [1. 🎓 导师]` 这类是**聊天记录标签**不是知识点；notes 里混进 `夜神月`。", "",
             "| 桶 | 原条数 | 现条数 | 删说话人标签 | 删含夜神月 |", "|---|---|---|---|---|"]
    for name, n0, n1, r1, r2 in stats:
        lines.append(f"| `{name}` | {n0:,} | {n1:,} | {r1} | {r2} |")
    lines += ["", "> 判据：题面标题命中 `导师/我的作答/学员/助手/延伸/导学/作答/对话`，"
              "或形如 `数字. emoji 角色` → 删；含 `夜神月` → 删。", "",
              "> `sft_persona` / `sft_persona_home` / `cont_persona` 里保留 `夜神月` —— "
              "那是人设与故事，属于刻意保留的内容。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
