# -*- coding: utf-8 -*-
"""A) HardBench-tool: can the model call calc/table tools and get the exact number?

Reuses HardBench arith/table prompts, asks for one JSON tool call, executes it
locally. Reports tool-valid / exec-ok / correct (and direct-number fallback).
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "eval"))
import _agent_probe as AP  # noqa: E402

DATA = REPO / "docs" / "bench" / "hardbench"
SYS = "你是会调用工具的助手。只输出一个 JSON 工具调用，不要解释。"


def calc_expr(expr: str):
    node = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
            if isinstance(n.op, ast.Mod):
                return a % b
        raise ValueError("bad expr")

    return ev(node)


def table_op(op: str, values: list):
    vals = [float(v) for v in values]
    if op == "sum":
        return sum(vals)
    if op == "max":
        return max(vals)
    if op == "min":
        return min(vals)
    if op == "avg":
        return sum(vals) / len(vals)
    if op == "count":
        return sum(1 for v in vals if v > 100)
    raise ValueError("bad op")


def extract_table_values(prompt: str) -> list[int]:
    vals = []
    for line in prompt.splitlines():
        m = re.match(r"^\s*[^\d,]+,\s*(\d+)\s*$", line)
        if m:
            vals.append(int(m.group(1)))
    return vals


def prompt_for(item: dict) -> str:
    if item["dim"] == "table":
        hint = "工具：table(op, values)，op 取 sum/max/min/avg/count，values 是金额列数字。\n"
        return f"请只输出一个 JSON 工具调用，不要解释。\n{hint}{item['q']}"
    return f"请只输出一个 JSON 工具调用，不要解释。\n问题：{item['q']}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name:path:ours|hf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="arith,table")
    ap.add_argument("--data-dir", default=str(REPO / "docs" / "bench" / "hardbench"))
    a = ap.parse_args()
    dims = [x for x in a.dims.split(",") if x]
    data_dir = pathlib.Path(a.data_dir)
    data = {d: json.loads((data_dir / f"{d}.json").read_text(encoding="utf-8")) for d in dims}
    report = {"models": {}}
    for spec in a.model:
        name, path, kind = spec.split(":", 2)
        adapter = AP.OursAdapter(path) if kind == "ours" else AP.HFAdapter(path)
        rows = []
        for dim in dims:
            for item in data[dim]:
                prompt = prompt_for(item)
                raw = adapter.chat([{"role": "system", "content": SYS},
                                    {"role": "user", "content": prompt}], max_new=160)
                calls = AP.parse_calls(raw)
                tool_ok = False
                result = None
                tool = args = None
                if calls:
                    tool, args, _ = calls[0]
                    try:
                        if tool == "calc" and dim == "arith":
                            result = calc_expr(str(args.get("expr", "")))
                        elif tool == "table" and dim == "table":
                            vals = args.get("values") or extract_table_values(item["q"])
                            result = table_op(str(args.get("op", "")), vals)
                        tool_ok = result is not None
                    except Exception:  # noqa: BLE001
                        tool_ok = False
                gold = float(item["ans"])
                correct = result is not None and abs(float(result) - gold) < 1e-6
                direct = False
                if not correct:
                    nums = re.findall(r"-?\d+(?:\.\d+)?", raw)
                    if nums and abs(float(nums[-1]) - gold) < 1e-6:
                        direct = True
                rows.append({"dim": dim, "id": item["id"], "tool": tool, "args": args,
                             "tool_ok": tool_ok, "result": result, "gold": gold,
                             "correct": correct, "direct": direct, "raw": raw[:300]})
            n = sum(1 for r in rows if r["dim"] == dim)
            k = sum(1 for r in rows if r["dim"] == dim and r["correct"])
            tv = sum(1 for r in rows if r["dim"] == dim and r["tool_ok"])
            print(f"{name} {dim}: correct {k}/{n}, tool_exec_ok {tv}/{n}", flush=True)
        report["models"][name] = {"kind": kind, "path": path, "rows": rows,
                                  "summary": {d: {"correct": sum(1 for r in rows if r["dim"] == d and r["correct"]),
                                                  "tool_ok": sum(1 for r in rows if r["dim"] == d and r["tool_ok"]),
                                                  "n": sum(1 for r in rows if r["dim"] == d)} for d in dims}}
        adapter.close()
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
