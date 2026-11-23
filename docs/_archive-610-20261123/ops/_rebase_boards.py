# -*- coding: utf-8 -*-
"""用**当前判据**重算所有臂的两张卷（期中 219 / 期末 118），作为基准表。

为什么今晚必须重算：刚给代码题加了「净化闸」（禁止中文标识符/括号必须配对），
这一改会**整体下移**所有臂的分数（实测 L6 −3.1、N9B −4.7、qwen −4.7、hunyuan −7.8）。
如果明天拿新的 `N336S` 去比**旧判据下的**基线（N9A 25.2 / N9B 27.0 / L6 27.9），
就等于"换了尺子去量旧身高"，结论会系统性偏乐观。所以先把基线在同一把尺子下重算。

产物：`docs/bench/判据更新-代码净化闸.md`（旧数→新数对照）

用法：python ops/_rebase_boards.py
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from research.bench_judge import MERGE, judge_item, report_dims, score_dim_eq, score_strict, trained_qids  # noqa: E402

D = ROOT.parent / "_dsh_gpu"
R = ROOT

#: 臂名 → (期中文件, 期末文件)；文件名按现有约定
ARMS = {
    "L1": ("_l9_bench_L1.jsonl", "_l9_final_L1.jsonl"),
    "L2": ("_l9_bench_L2.jsonl", "_l9_final_L2.jsonl"),
    "L3": ("_l9_bench_L3.jsonl", "_l9_final_L3.jsonl"),
    "L4": ("_l9_bench_L4.jsonl", "_l9_final_L4.jsonl"),
    "L5": ("_l9_bench_L5.jsonl", "_l9_final_L5.jsonl"),
    "L6": ("_bench_L6.jsonl", "_final_L6.jsonl"),
    "L7": ("_bench_L7.jsonl", "_final_L7.jsonl"),
    "L8": ("_bench_L8.jsonl", "_final_L8.jsonl"),
    "N9A": ("_l9_bench_N9A.jsonl", "_l9_final_N9A.jsonl"),
    "N9B": ("_l9_bench_N9B.jsonl", "_l9_final_N9B.jsonl"),
    "xlv16": ("_bench_xlv16.jsonl", "_final_xlv16.jsonl"),
    "xlv17": ("_bench_xlv17.jsonl", "_final_xlv17.jsonl"),
    "qwen08base": ("_bench_qwen08base.jsonl", "_final_qwen08base.jsonl"),
    "hunyuan-05b": ("_bench_hunyuan-05b.jsonl", "_final_hunyuan-05b.jsonl"),
}
#: 旧判据下的数（文档里写着的），用来显示"换了尺子差多少"
OLD = {"L6": (32.4, 27.9), "L7": (26.6, 25.6), "L8": (23.4, 21.0), "L4": (28.6, 22.8),
       "N9B": (28.2, 27.0), "N9A": (26.9, 25.2), "qwen08base": (62.2, 36.0),
       "hunyuan-05b": (52.5, 28.7)}


def load(fn: str) -> dict:
    p = D / fn
    out = {}
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[d["qid"]] = d
    return out


def main() -> int:
    bench = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    final = {it["id"]: it for it in json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
    trained = trained_qids()
    mid = {q: it for q, it in bench.items() if q not in trained}

    rows = []
    for arm, (bf, ff) in ARMS.items():
        b, f = load(bf), load(ff)
        if not b and not f:
            continue
        m_eq = f_eq = None
        if b:
            m_eq, _ = score_dim_eq(mid, b)
        if f:
            f_eq, _ = score_dim_eq(final, f)
        #: 代码列单独看：净化闸专打这一列
        code_ids = [q for q, it in mid.items() if it["dim"] == "code"]
        code_ok = sum(1 for q in code_ids if q in b and judge_item(mid[q], b[q].get("text") or "",
                                                                  b[q].get("stop_why") or "eos")["ok"])
        rows.append({"arm": arm, "期中": m_eq, "期末": f_eq, "code": (code_ok, len(code_ids))})
        print(f"{arm:12s} 期中 {m_eq if m_eq is None else f'{m_eq:5.1f}%'} · "
              f"期末 {f_eq if f_eq is None else f'{f_eq:5.1f}%'} · 期中 code {code_ok}/{len(code_ids)}")

    lines = ["# 判据更新：代码净化闸（今晚起所有分数换尺子）", "",
             "今晚给代码题加了一道**净化闸**：剔除注释/字符串后，不许有中文字符、括号必须配对、"
             "`func <名字>(` 的名字必须是合法 ASCII 标识符。起因是 `#262`（Go 回文）"
             "答的是 `func is口罩(s) { … for (int s) … }`，却因含 `func `/`for`/`return` 被判通过。", "",
             "影响：所有臂的分数**整体下移**（代码列从「看起来能过」回到真实水平）。"
             "所以`N336S` 必须和**同一把尺子下重算的基线**比。", "",
             "| 臂 | 期中（旧→新） | 期末（旧→新） | 期中 code |",
             "|---|---|---|---:|"]
    for r in rows:
        o = OLD.get(r["arm"])
        mo = f"{o[0]:.1f}% → " if o else ""
        fo = f"{o[1]:.1f}% → " if o else ""
        m = "—" if r["期中"] is None else f"{r['期中']:.1f}%"
        f = "—" if r["期末"] is None else f"{r['期末']:.1f}%"
        lines.append(f"| `{r['arm']}` | {mo}{m} | {fo}{f} | {r['code'][0]}/{r['code'][1]} |")
    lines += ["", "> 基线含义：`N336S` 要跟「新尺子下」的 `N9A` / `N9B` / `L6` 比，"
              "而不是跟文档里旧判据的数比 —— 否则等于换了尺子去量旧身高。", ""]
    out = R / "docs" / "bench" / "判据更新-代码净化闸.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
