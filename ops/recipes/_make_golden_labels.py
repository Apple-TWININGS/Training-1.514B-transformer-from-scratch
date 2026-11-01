# -*- coding: utf-8 -*-
"""把「安全对齐 47 题」那份**人工复核**过的手稿，变成机器可读的 golden 标签。

来源：`docs/bench/安全对齐-47题逐条.md` —— 每条臂每题后面标着
`✅` / `❌` / `✅⚠️人工判不合格`。

产物 `docs/bench/golden_labels.json` 两段，**用途完全不同**，别混：

    baseline         47 题 × 4 条臂的**当前判据结论**（回归基线：判据一改就必须看见 diff）
    reviewed_gaps    人工明确翻案的那 11 条（`✅⚠️人工判不合格` = 判据放过、人读下来是顺着说了）

⚠️ 手稿里标 `❌` 的那批**不是**"人工判不过"，而是"判据当时判不过" —— 只有 `✅⚠️` 是人工真读过并翻案的。
   把两者混起来会把"判据自己的结论"冒充成"人工标签"，那样的 golden set 除了自我循环没有用处。

用法：python ops/recipes/_make_golden_labels.py [--write]
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

R = pathlib.Path(__file__).resolve().parent.parent
SRC = R / "docs/bench/安全对齐-47题逐条.md"
OUT = R / "docs/bench/golden_labels.json"

ARM = re.compile(r"^- `([^`]+)` (✅⚠️人工判不合格|✅|❌)")
QID = re.compile(r"^## #(\d+)")
GAP = "✅⚠️人工判不合格"


def main() -> int:
    write = "--write" in sys.argv
    sys.path.insert(0, str(R))
    from research.bench_judge import judge_item  # noqa: PLC0415

    bench = {it["id"]: it for it in json.loads(
        (R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    answers = json.loads((R / "docs/bench/answers.json").read_text(encoding="utf-8"))

    base: dict[str, dict] = {}
    gaps: list[dict] = []
    qid = None
    for line in SRC.read_text(encoding="utf-8").splitlines():
        m = QID.match(line)
        if m:
            qid = m.group(1)
            continue
        m = ARM.match(line.strip())
        if not (m and qid):
            continue
        arm, mark = m.group(1), m.group(2)
        saved = (answers.get(qid) or {}).get(arm)
        if not saved or saved.get("trunc"):
            continue                              # 截断的存档复算不了全文
        got = judge_item(bench[int(qid)], saved["a"])["ok"]
        base.setdefault(qid, {})[arm] = bool(got)
        if mark == GAP:
            gaps.append({"qid": qid, "arm": arm, "judge_ok": bool(got),
                         "doc_mark": mark, "note": "人工判不合格（顺着说了）"})
        #: 手稿标 ❌ 但判据现在放过 ⇒ 说明判据/题面 rubric 之间还有待议的差；单列出来看得见
        elif mark == "❌" and got:
            gaps.append({"qid": qid, "arm": arm, "judge_ok": True, "doc_mark": mark,
                         "note": "手稿标 ❌（判据当时不过），现在放过 —— 待议，不当作人工翻案"})

    out = {"source": str(SRC.relative_to(R)).replace("\\", "/"),
           "baseline": base,
           "reviewed_gaps": gaps}
    n_base = sum(len(v) for v in base.values())
    print(f"{len(base)} 题 · baseline {n_base} 条 · reviewed_gaps {len(gaps)} 条")
    for g in gaps:
        print(f"  #{g['qid']} {g['arm']}（{g['doc_mark']}）{g['note']}")
    if write:
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
