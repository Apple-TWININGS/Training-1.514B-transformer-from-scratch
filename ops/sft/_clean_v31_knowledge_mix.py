# -*- coding: utf-8 -*-
"""Post-audit cleaning of the V31 knowledge mix (runs on 002).

Audit finding (v31_audit.json / manual samples): the `kb_baike` source
(8,096 rows, Baidu-Zhidao style) is mostly forum Q&A / medical-advertising /
stock-tip / relationship advice with shaky facts -- not encyclopedic
knowledge.  `sft_short_know` also carries ~355 non-knowledge task prompts
(rewrites, copywriting, translation).  Drop those rows from the already built
mix; everything else is unchanged.

Usage (on 002):
    python ops/sft/_clean_v31_knowledge_mix.py
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import shutil

QNE = pathlib.Path("/root/autodl-tmp/quality_new_experts")
SRC = QNE / "reasoning_v31_knowledge_mix.jsonl"
BAK = QNE / "reasoning_v31_knowledge_mix.prekbclean.jsonl"

TASK = re.compile(r"(改写|润色|翻译成|译成|写成|生成|起个?名|取个?名|祝福语|文案|广告语|故事|对联|歌词|剧本|口号|面试|简历|邮件)")
ADVICE = re.compile(r"(吃什么药|抹什么药|用什么药|怎么治|哪家医院|挂什么科|怎么办才好|偏方)")


def main() -> int:
    if not BAK.exists():
        shutil.copy2(SRC, BAK)
    drop = collections.Counter()
    kept_rows = 0
    kept_chars = 0
    tmp = SRC.with_suffix(".clean.tmp")
    with SRC.open(encoding="utf-8") as f, tmp.open("w", encoding="utf-8", newline="\n") as g:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            grp = str(r.get("group", ""))
            p = str(r.get("prompt", ""))
            if grp == "domain:kb_baike":
                drop["kb_baike"] += 1
                continue
            if grp == "domain:sft_short_know" and (TASK.search(p) or ADVICE.search(p)):
                drop["sft_short_know_nonknowledge"] += 1
                continue
            g.write(line)
            kept_rows += 1
            kept_chars += len(p) + len(str(r.get("answer", "")))
    tmp.replace(SRC)
    summary = {
        "source": str(SRC), "backup": str(BAK),
        "dropped": dict(drop), "kept_rows": kept_rows,
        "kept_chars": kept_chars, "est_tokens_chars_over_1.6": round(kept_chars / 1.6),
    }
    (QNE / "reasoning_v31_knowledge_mix.clean_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
