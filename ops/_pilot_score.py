# -*- coding: utf-8 -*-
"""给 200 条正交 pilot 打分：**按意图 / 句法 / 场景三面切开看**，而不是只看一个总分。

为什么要切：总分只会告诉"又是 3 成"，切面才回答那个真问题 ——
如果掉分集中在某一**句法**（比如"否定句式"），那是指令解析的问题；
集中在某一**意图**（比如"步骤"），那是缺"分步说"这种语料；
三面都差不多、一起低，才是模型本身的上限。

用法：
    python ops/_pilot_score.py --in pilot_L6.jsonl --in pilot_L8.jsonl
    python ops/_pilot_score.py --in x.jsonl --md docs/bench/pilot200-结果.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.bench_judge import judge_item  # noqa: E402


def load(path: str) -> dict[int, dict]:
    out = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["qid"]] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", action="append", required=True)
    ap.add_argument("--bench", default=str(R / "docs/bench/bench_pilot200.json"))
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    items = {it["id"]: it for it in json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))}
    names = {"pilot_intent": "意图", "pilot_syntax": "句法", "pilot_scene": "场景"}
    rows = []
    for f in a.inputs:
        recs = load(f)
        if not recs:
            print(f"跳过 {f}：空")
            continue
        arm = pathlib.Path(f).stem.replace("pilot_", "")
        by = {k: collections.defaultdict(lambda: [0, 0]) for k in names}
        ok = 0
        for qid, it in items.items():
            rec = recs.get(qid)
            if not rec:
                continue
            good = judge_item(it, rec.get("text") or "", rec.get("stop_why") or "eos")["ok"]
            ok += bool(good)
            for k in names:
                cell = by[k][it[k]]
                cell[0] += bool(good)
                cell[1] += 1
        n = sum(1 for q in items if q in recs)
        rows.append((arm, ok, n, by))
        print(f"{arm}: {ok}/{n} = {100 * ok / max(1, n):.1f}%")
        for k, label in names.items():
            parts = " · ".join(f"{v}={cell[0]}/{cell[1]}" for v, cell in sorted(by[k].items()))
            print(f"   {label}：{parts}")

    if a.md and rows:
        L = ["# 200 条正交 pilot：换一层皮还认不认得", "",
             "> 设计见 `ops/recipes/_make_pilot_orthogonal.py`：5 意图 × 4 句法 × 10 场景 = 200 条，",
             "> 判据只要求「该意图该有的骨架」，不要求某个知识点 ⇒ 背题号没用。", ""]
        for arm, ok, n, by in rows:
            L += [f"## `{arm}`：{ok}/{n} = {100 * ok / max(1, n):.1f}%", ""]
            for k, label in names.items():
                L.append(f"| {label} | 通过 / 题数 |")
                L.append("|---|---|")
                for v, (g, t) in sorted(by[k].items()):
                    L.append(f"| {v} | {g}/{t} |")
                L.append("")
        pathlib.Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"→ {a.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
