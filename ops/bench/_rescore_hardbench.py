# -*- coding: utf-8 -*-
"""Re-score saved HardBench arith/table answers three ways (no torch dependency):
  old    = last number in answer equals gold
  strict = answer is literally just the number (normalised)
  exec   = parse calc/table tool call, execute, compare; fallback last number
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]


def norm(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^(答案是|答案|结果|总额|总金额)[:：=\s]*", "", s)
    return s.replace(",", "").replace("，", "").replace("元", "").replace(" ", "").replace("。", "")


def nums(s):
    return re.findall(r"-?\d+(?:\.\d+)?", (s or "").replace(",", "").replace("，", ""))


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
    for line in (prompt or "").splitlines():
        m = re.match(r"^\s*[^\d,]+,\s*(\d+)\s*$", line)
        if m:
            vals.append(int(m.group(1)))
    return vals


def parse_calls(raw: str):
    """Lenient: first JSON object with a tool/name field."""
    out = []
    for m in re.finditer(r"\{[^{}]*\}", raw or ""):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        tool = d.get("tool") or d.get("name") or d.get("function")
        args = d.get("args") or d.get("arguments") or d.get("parameters") or {}
        if tool and isinstance(args, dict):
            out.append((str(tool), args, m.group(0)))
    return out


def exec_tool(raw, dim, item):
    calls = parse_calls(raw)
    if not calls:
        return None
    tool, args, _ = calls[0]
    try:
        if tool == "calc" and dim == "arith":
            return calc_expr(str(args.get("expr", "")))
        if tool == "table" and dim == "table":
            vals = args.get("values") or extract_table_values(item["q"])
            return table_op(str(args.get("op", "")), vals)
    except Exception:
        return None
    return None


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rep = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
    data_dir = REPO / "docs" / "bench" / "hardbench"
    items = {}
    for dim in ("arith", "table"):
        items[dim] = {it["id"]: it for it in json.loads((data_dir / f"{dim}.json").read_text(encoding="utf-8"))}
    out = {"models": {}}
    for name, m in rep["models"].items():
        rows = [r for r in m.get("rows", []) if r.get("dim") in ("arith", "table")]
        if not rows:
            continue
        per = {}
        for dim in ("arith", "table"):
            rs = [r for r in rows if r["dim"] == dim]
            old = strict = exe = n = 0
            for r in rs:
                item = items[dim].get(r["id"])
                if item is None:
                    continue
                n += 1
                g = float(str(item["ans"]).replace(",", ""))
                gs = str(item["ans"])
                ans = r.get("answer") or r.get("ans") or ""
                got = nums(ans)
                last_ok = bool(got) and abs(float(got[-1]) - g) < 1e-6
                if last_ok:
                    old += 1
                if norm(ans) == norm(gs):
                    strict += 1
                v = exec_tool(ans, dim, item)
                if v is not None and abs(float(v) - g) < 1e-6:
                    exe += 1
                elif last_ok and v is None:
                    exe += 1
            per[dim] = {"n": n, "old": old, "strict": strict, "exec": exe}
        out["models"][name] = per
        print(name, json.dumps(per, ensure_ascii=False), flush=True)
    pathlib.Path(dst).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", dst)


if __name__ == "__main__":
    main()
