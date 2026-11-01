#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""删掉「题面只有编号/符号、没有实际内容」的样本（用户 2026-10-31 指出）。

判据：把题面里的 `问：`/`答：`/`讲讲「」` 与标点、数字、emoji、空白都去掉后，
**剩下的中文或英文字母少于 4 个** → 这条题面对模型没有信息（如 `讲讲「64 0.4 0.3」`）。

产物：就地覆盖 `docs/sft/buckets_final4/*.jsonl` + 报告。
"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path("docs/sft/buckets_final4")
REPORT = pathlib.Path("docs/sft/_empty_prompt_fix.md")

STRIP = re.compile(
    r"问[：:]|答[：:]|讲讲|[\s\d\.、。:：;；,，\-_/|()（）\[\]【】#*`~\"'“”‘’!！?？+=<>…·]"
    r"|[\U0001F000-\U0001FAFF\u2600-\u27BF\u2190-\u21FF]"
)


def content_len(s: str) -> int:
    return len(STRIP.sub("", str(s or "")))


def main() -> int:
    stats = []
    for p in sorted(D.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = [r for r in rows if content_len(r.get("prompt")) >= 4]
        dropped = len(rows) - len(kept)
        if dropped:
            with open(p, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.append((p.stem, len(rows), len(kept), dropped))
        if dropped:
            print(f"  {p.stem:<22}{len(rows):>7,} → {len(kept):>7,}（删 {dropped}）")

    lines = ["# 空题面清理（2026-10-31）", "",
             "用户指出：有些 prompt 只有编号没有内容（如 `讲讲「64 0.4 0.3」`）。", "",
             "判据：题面去掉问/答/讲讲、数字、标点、emoji 后，**有效字符 < 4** → 删。", "",
             "| 桶 | 原条数 | 现条数 | 删除 |", "|---|---|---|---|"]
    for name, n0, n1, d in stats:
        if d:
            lines.append(f"| `{name}` | {n0:,} | {n1:,} | {d} |")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
