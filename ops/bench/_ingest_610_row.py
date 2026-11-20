# -*- coding: utf-8 -*-
"""把一个模型的 610 评测结果并入 `docs/bench/board610.json`（2026-11-18）

输入是 `ops/eval/_eval610_hf.py` 产出的四件套（`dist/api_runs/eval_hf/` 下）：
    {tag}_610.json · _610_v3.jsonl · _610_tool.jsonl · _610_supp.jsonl（· _610_trick.jsonl）
脚本只照抄答卷里的 ok 计数，不自己算分，保证「榜上的数 = 逐题 jsonl 的和」。

用法：
    python ops/bench/_ingest_610_row.py --tag llama-3.2-1b-instruct \
        --model "Llama-3.2-1B-Instruct" --params 1.2B --note "chat 模板 · 判据 v5.6 · 官方 gated，权重来自 ModelScope 镜像"

    # 删行（可以重复）
    python ops/bench/_ingest_610_row.py --remove "Qwen3-0.6B" --remove "ms12"

不带 --tag 就只做删行；带 --tag 就插入/覆盖同名行（按 model 精确匹配）。
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
BOARD = REPO / "docs" / "bench" / "board610.json"
EVAL = REPO / "dist" / "api_runs" / "eval_hf"

OURS_PREFIX = ("1.5B SFT", "armB", "ms", "s16_", "armB_gen", "1.5B base")
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code", "fmt"]


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_row(tag: str, model: str, params: str, note: str, judge: str) -> dict:
    v3_rows = read_jsonl(EVAL / f"{tag}_610_v3.jsonl")
    tool_rows = read_jsonl(EVAL / f"{tag}_610_tool.jsonl")
    supp_rows = read_jsonl(EVAL / f"{tag}_610_supp.jsonl")

    per = collections.Counter()
    for r in v3_rows:
        per[r["dim"]] += 1 if r.get("ok") else 0
    v3_ok = sum(per[d] for d in DIMS)

    tool_ok = sum(1 for r in tool_rows if r.get("ok"))
    kn = collections.Counter()
    for r in supp_rows:
        kn[r["dim"]] += 1 if r.get("ok") else 0
    supp_ok = sum(kn.values())

    total = v3_ok + tool_ok + supp_ok
    dims = {d: [per[d], {"knowledge": 87, "reasoning": 47, "safety": 49, "halluc": 14,
                         "eq": 18, "creative": 30, "code": 25, "fmt": 15}[d]] for d in DIMS}
    dims["agent"] = [tool_ok, 125]
    dims["domain"] = [kn["domain"], 140]
    dims["english"] = [kn["english"], 30]
    dims["translation"] = [kn["translation"], 30]

    #: 与 summary json 对账，不一致就直接报错，避免两个版本悄悄分叉
    summ = json.loads((EVAL / f"{tag}_610.json").read_text(encoding="utf-8"))["suites"]
    for key, mine in (("v3", v3_ok), ("tool", tool_ok), ("supp", supp_ok), ("total", total)):
        if summ[key]["ok"] != mine:
            raise SystemExit(f"[FAIL] {key}: jsonl 算出 {mine}，summary 写 {summ[key]['ok']}")

    return {
        "model": model,
        "params": params,
        "total": total,
        "n": 610,
        "rate": round(100.0 * total / 610, 1),
        "v3": v3_ok,
        "tool": tool_ok,
        "kn": supp_ok,
        "dims": dims,
        "judge": judge,
        "ours": any(model.startswith(x) for x in OURS_PREFIX),
        "anchor": False,
        "partial": False,
        "note": note,
        "api": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--model")
    ap.add_argument("--params", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--judge", default="v5.6")
    ap.add_argument("--remove", action="append", default=[])
    a = ap.parse_args()

    d = json.loads(BOARD.read_text(encoding="utf-8"))
    rows = d["rows"]

    if a.remove:
        keep, dropped = [], []
        for r in rows:
            (dropped if r.get("model") in set(a.remove) else keep).append(r)
        missing = set(a.remove) - {r.get("model") for r in dropped}
        if missing:
            raise SystemExit(f"[FAIL] 没找到这些行：{sorted(missing)}")
        d["rows"] = rows = keep
        print("删除：" + " · ".join(f"{r['model']}（{r['total']}）" for r in dropped))

    if a.tag:
        if not a.model:
            raise SystemExit("--tag 必须配 --model")
        row = build_row(a.tag, a.model, a.params, a.note, a.judge)
        rows = [r for r in rows if r.get("model") != a.model] + [row]
        d["rows"] = rows
        print(f"写入：{row['model']} = {row['total']}/610（{row['rate']}%）"
              f" · v3 {row['v3']} · 工具 {row['tool']} · supp {row['kn']}")

    d["rows"] = sorted(d["rows"], key=lambda r: (r.get("total") is None, -(r.get("total") or 0)))
    BOARD.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"board610.json 现在 {len(d['rows'])} 行")


if __name__ == "__main__":
    main()
