#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""610 判据放水审计：把 dist/judge_v5 的几处宽松规则逐层关掉，重判 S16 vs S16+50M CPT。

层次：
  L0 原版（v5.6+patch+key1123b）
  L1 去掉"短答案宽容"：`if _gi > 0 and len(_body_chars) <= 20: continue`
     —— 正文 <=20 字时，第一组关键词命中后，后面几组直接放过（EPC "设计、设计、咨询。" 就这样过）
  L2 L1 + 去掉长关键词(>=4)的"子序列"命中（`_kw_hit` 里 `all(ch in it for ch in w)`）
     —— `analyses` ⊂ `analysis`、`1024` ⊂ 乱算、`3.14` ⊂ `2.1416…`、`price`⊂代码
  L3 L2 + 去掉 want 首小句 alias 命中
  L4 L3 + 推理数值题目标数字从 want 的"第一个"改成"最后一个"
     —— 原版取 want 第一个数字（"6 天""3 支笔""10 千克"），60-6=48 / 15-3=12 因此判对

用法：python docs/bench/board610-20261231/_strict_audit.py
输出：strict_audit.json（同目录），并打印汇总。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "dist/judge_v5"))

import judge as base_judge  # noqa: E402

IMPL = (REPO / "dist/judge_v5/_bench_judge_impl.py").read_text(encoding="utf-8")
REAS = (REPO / "dist/judge_v5/_judge_reasoning_impl.py").read_text(encoding="utf-8")

LEN_BLOCK = "            if _gi > 0 and len(_body_chars) <= 20:\n                continue\n"
SUB_BLOCK = "    if len(w) >= 4:\n        it = iter(flat)\n        if all(ch in it for ch in w):\n            return True\n"
ALIAS_BLOCK = "            _alias = str(item.get(\"want\") or \"\").split(\"，\")[0].strip()\n            if _alias and _kw_hit(flat, _alias):\n                continue\n"
assert LEN_BLOCK in IMPL and SUB_BLOCK in IMPL and ALIAS_BLOCK in IMPL, "judge source changed; update audit blocks"

LEVELS = {
    0: "L0 原版 v5.6+patch+key1123b",
    1: "L1 去短答案宽容",
    2: "L2 +去长词子序列",
    3: "L3 +去 want alias",
    4: "L4 +推理数字取 want 最后一个",
}


def make(level: int):
    s, r = IMPL, REAS
    if level >= 1:
        s = s.replace(LEN_BLOCK, "")
    if level >= 2:
        s = s.replace(SUB_BLOCK, "")
    if level >= 3:
        s = s.replace(ALIAS_BLOCK, "")
    if level >= 4:
        r = r.replace("        target = m[0]", "        target = m[-1]")
    rmod = types.ModuleType("_judge_reasoning_impl")
    rmod.__file__ = str(REPO / "dist/judge_v5/_judge_reasoning_impl.py")
    exec(compile(r, "reas", "exec"), rmod.__dict__)
    sys.modules["_judge_reasoning_impl"] = rmod
    m = types.ModuleType("impl_v")
    m.__name__ = "impl_v"
    m.__file__ = str(REPO / "dist/judge_v5/_bench_judge_impl.py")
    exec(compile(s, "impl", "exec"), m.__dict__)
    return m


def main() -> int:
    rows = json.loads((HERE / "merged.json").read_text(encoding="utf-8"))
    bench = {}
    for suite, p, skip in [("v3", "docs/bench/bench300-v3-1123.json", True),
                           ("tool", "dist/20261122/bench/tool_125.json", False),
                           ("supp", "dist/20261122/bench/supp_200.json", False)]:
        items = json.loads((REPO / p).read_text(encoding="utf-8"))
        if isinstance(items, dict):
            items = items.get("items") or items.get("questions") or []
        for it in items:
            if skip and it.get("dim") == "agent":
                continue
            bench[(suite, str(it.get("id")))] = it

    base = {}
    for r in rows:
        bi = bench[(r["suite"], str(r["id"]))]
        base[(r["suite"], str(r["id"]))] = (bool(base_judge.judge_item(bi, r["s16"]).get("ok")),
                                            bool(base_judge.judge_item(bi, r["den"]).get("ok")))

    out = {"levels": {}, "lost": {}}
    dims = ["agent", "code", "creative", "domain", "english", "eq", "fmt", "halluc", "knowledge", "reasoning", "safety", "translation"]
    for lv in range(5):
        m = make(lv)
        per = {"s16": 0, "den": 0}
        dimok = {"s16": collections.Counter(), "den": collections.Counter()}
        trans = collections.Counter()
        changed = []
        for r in rows:
            key = (r["suite"], str(r["id"]))
            bi = bench[key]
            a, b = bool(m.judge_item(bi, r["s16"]).get("ok")), bool(m.judge_item(bi, r["den"]).get("ok"))
            per["s16"] += a
            per["den"] += b
            if a:
                dimok["s16"][r["dim"]] += 1
            if b:
                dimok["den"][r["dim"]] += 1
            trans[(a, b)] += 1
            if (a, b) != base[key]:
                changed.append({"suite": r["suite"], "id": r["id"], "dim": r["dim"], "q": r["q"],
                                "base": [base[key][0], base[key][1]], "new": [a, b]})
        out["levels"][str(lv)] = {
            "name": LEVELS[lv], "s16": per["s16"], "den": per["den"], "delta": per["den"] - per["s16"],
            "transitions": {f"{int(k[0])}{int(k[1])}": v for k, v in trans.items()},
            "dims": {d: {"s16": dimok["s16"].get(d, 0), "den": dimok["den"].get(d, 0)} for d in dims if dimok["s16"].get(d, 0) or dimok["den"].get(d, 0)},
            "changed_vs_base": len(changed),
            "changed": changed,
        }
        print(f"{LEVELS[lv]:36s}  S16={per['s16']:3d}  dense={per['den']:3d}  Δ={per['den']-per['s16']:+d}  changed_vs_base={len(changed)}")

    # 逐模型：原版判对、严格版(L4)判错的题（掉分来源）
    m4 = make(4)
    for who in ("s16", "den"):
        lost = []
        for r in rows:
            key = (r["suite"], str(r["id"]))
            bi = bench[key]
            a = bool(m4.judge_item(bi, r[who]).get("ok"))
            if base[key][0 if who == "s16" else 1] and not a:
                lost.append({"suite": r["suite"], "id": r["id"], "dim": r["dim"], "q": r["q"], "ans": r[who]})
        out["lost"][who] = lost
        print(f"{who}: 原版判对但 L4 判错 {len(lost)} 条；by dim {dict(collections.Counter(x['dim'] for x in lost))}")

    # EPC 示例逐层
    epc = next(r for r in rows if "EPC" in r["q"])
    bi = bench[(epc["suite"], str(epc["id"]))]
    ex = {}
    for lv in range(5):
        m = make(lv)
        ex[str(lv)] = {"s16": m.judge_item(bi, epc["s16"]), "den": m.judge_item(bi, epc["den"])}
    out["epc_example"] = {"q": epc["q"], "s16_ans": epc["s16"], "check": bi.get("check"), "want": bi.get("want"), "verdicts": ex}
    print("EPC:", {k: (v["s16"].get("ok"), v["den"].get("ok")) for k, v in ex.items()})

    (HERE / "strict_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", HERE / "strict_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
