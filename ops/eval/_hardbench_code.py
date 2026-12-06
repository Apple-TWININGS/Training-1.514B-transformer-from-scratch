# -*- coding: utf-8 -*-
"""A3) HardBench-code: ask for one line of Python; execute the print(...) expression."""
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

DATA = REPO / "docs" / "bench" / "hardbench" / "arith.json"
SYS = "你是会写代码的助手。只输出一行 Python 代码，不要解释。"


def safe_eval(expr: str):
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
            if isinstance(n.op, ast.Pow):
                return a ** b
        raise ValueError("bad expr")

    return ev(ast.parse(expr, mode="eval"))


def extract_print(text: str) -> str:
    m = re.search(r"print\s*\((.*)\)", text, re.S)
    if m:
        return m.group(1).strip()
    # fallback: first line that looks like an expression
    for line in text.splitlines():
        line = line.strip().strip("`")
        if line and not line.startswith("#"):
            return line
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name:path:ours|hf")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = json.loads(DATA.read_text(encoding="utf-8"))
    report = {"models": {}}
    for spec in a.model:
        name, path, kind = spec.split(":", 2)
        adapter = AP.OursAdapter(path) if kind == "ours" else AP.HFAdapter(path)
        rows = []
        for item in items:
            prompt = f"请只输出一行 Python 代码，用 print 输出结果，不要解释。\n问题：{item['q']}"
            raw = adapter.chat([{"role": "system", "content": SYS},
                                {"role": "user", "content": prompt}], max_new=160)
            expr = extract_print(raw)
            result = None
            try:
                result = safe_eval(expr)
            except Exception:  # noqa: BLE001
                result = None
            gold = float(item["ans"])
            correct = result is not None and abs(float(result) - gold) < 1e-6
            rows.append({"id": item["id"], "expr": expr, "result": result, "gold": gold,
                         "correct": correct, "raw": raw[:300]})
        n = len(rows)
        k = sum(1 for r in rows if r["correct"])
        ex = sum(1 for r in rows if r["result"] is not None)
        print(f"{name}: correct {k}/{n}, code_exec_ok {ex}/{n}", flush=True)
        report["models"][name] = {"path": path, "summary": {"correct": k, "exec_ok": ex, "n": n}, "rows": rows}
        adapter.close()
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
