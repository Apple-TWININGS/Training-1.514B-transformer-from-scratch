#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""生成「代码评测题」并用**真跑单测**验证（只做 Python，其余语言本机跑不了）。

三类，验证标准不同：
  code_impl     给需求 → 参考实现；要求参考实现**跑过全部断言**
  code_debug    给有 bug 的代码 → 要求「有 bug 版**至少挂一条**断言，修好版**全过**」
  code_refactor 给能跑但写得差的代码 → 要求「原始版和重构版**都全过**」（功能不变）

每条样本存：q（题面）、want（参考实现）、tests（断言）、check="unit_test"
验证不过的直接丢，不写进题库——**宁可少，不能有坏题**。

用法：
  python ops/eval/_gen_bench_code.py --n 5 --pilot
  python ops/eval/_gen_bench_code.py --n 100
"""
import argparse
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "sft"))
from _build_internal_qa2 import get_key, call   # noqa: E402

OUT = pathlib.Path("docs/bench/twoversion/gen_code.json")
PY = sys.executable

SPEC = {
"code_impl": """造一道**Python 编程题**。要求：
- 题目一句话说清输入输出（要有明确的函数名和签名）
- 参考实现（solution）必须正确、无第三方依赖、纯标准库
- 4 条断言（tests），覆盖：正常情况、边界（空/1 个元素）、一个易错点
严格输出 JSON（不要 Markdown 围栏）：
{"q": "题目", "solution": "def f(...): ...", "tests": "assert f(...) == ...\\nassert ..."}""",
"code_debug": """造一道**Python 找 bug 题**。要求：
- 给一段"看起来对、其实有 bug"的代码（buggy），bug 要是真实的（边界/off-by-one/类型/可变默认参数等）
- 再给修好的版本（solution）
- 4 条断言（tests）：buggy 版至少挂 1 条，solution 版全过
- 题面只说现象（"这段代码在某些输入下结果不对"），**不要说 bug 在哪**
严格输出 JSON（不要 Markdown 围栏）：
{"q": "题面", "buggy": "def f(...): ...", "solution": "def f(...): ...", "tests": "assert ..."}""",
"code_refactor": """造一道**Python 重构题**。要求：
- 给一段**能跑但写得差**的代码（original）：重复、命名差、嵌套深、或效率低
- 给重构后的版本（solution）：功能完全不变
- 4 条断言（tests）：两个版本都必须全过（证明功能没变）
严格输出 JSON（不要 Markdown 围栏）：
{"q": "题面（说明要保留的行为）", "original": "def f(...): ...", "solution": "def f(...): ...", "tests": "assert ..."}""",
}

rng = random.Random(20261109)


def run_py(code: str, timeout: int = 15):
    """跑一段 Python；返回 (ok, 输出)。"""
    fd, p = tempfile.mkstemp(suffix=".py")
    os.close(fd)
    try:
        pathlib.Path(p).write_text(code, encoding="utf-8")
        r = subprocess.run([PY, p], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr)[-800:]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:  # noqa: BLE001
        return False, "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            os.remove(p)
        except Exception:
            pass


def parse_json(txt: str):
    t = txt.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def verify(kind: str, d: dict) -> tuple[bool, str]:
    """真跑验证。返回 (是否可用, 原因)。"""
    tests = d.get("tests", "")
    if len(tests) < 20 or "assert" not in tests:
        return False, "tests 太弱"

    ok_sol, out_sol = run_py(d.get("solution", "") + "\n" + tests)
    if not ok_sol:
        return False, "参考实现跑不过断言: " + out_sol[:200]

    if kind == "code_impl":
        return True, "参考实现全过"

    if kind == "code_debug":
        ok_bug, out_bug = run_py(d.get("buggy", "") + "\n" + tests)
        if ok_bug:
            return False, "buggy 版居然全过 —— 不是有效 bug 题"
        return True, "buggy 版挂掉、参考实现全过"

    if kind == "code_refactor":
        ok_orig, out_orig = run_py(d.get("original", "") + "\n" + tests)
        if not ok_orig:
            return False, "原始版就跑不过断言（题面说它『能跑』）: " + out_orig[:200]
        return True, "原始版与重构版都全过"

    return False, "未知类型"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--kinds", default="", help="只跑指定类型，逗号分隔")
    a = ap.parse_args()
    key = get_key()

    #: 目标：impl 30 · debug 40 · refactor 30（其余 100 题的 explain/algo 需人工抽检，
    #: 这里只做能自动验证的 100 条）
    plan = ["code_impl"] * 30 + ["code_debug"] * 40 + ["code_refactor"] * 30
    if a.kinds:
        ks = [k.strip() for k in a.kinds.split(",") if k.strip()]
        plan = (plan * 3)
        plan = [k for k in plan if k in ks]
    plan = plan[:a.n]

    rows, fail = [], 0
    for i, kind in enumerate(plan):
        good = False
        for _ in range(4):
            txt = call(key, SPEC[kind] + "\n\n只输出 JSON，不要任何解释。")
            d = parse_json(txt)
            if not d or "q" not in d or "solution" not in d:
                continue
            ok, why = verify(kind, d)
            if not ok:
                continue
            rows.append({
                "uid": "%s-gen%03d" % (kind, len([r for r in rows if r["dim"] == kind]) + 1),
                "volume": "code", "dim": kind, "q": d["q"].strip(),
                "want": d["solution"], "points": [],
                "tests": d["tests"],
                "buggy": d.get("buggy", ""), "original": d.get("original", ""),
                "check": "unit_test", "max_tok": 512,
                "src": "gen:code", "holdout": True, "verify_note": why,
            })
            good = True
            break
        if not good:
            fail += 1
        if (i + 1) % 10 == 0:
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print("  %d/%d · 入卷 %d · 丢弃 %d" % (i + 1, len(plan), len(rows), fail), flush=True)
        if a.pilot and len(rows) >= 3:
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print("\n入卷 %d 条（丢弃 %d）· %s" % (len(rows), fail, OUT))
    print("  分布:", dict(Counter(r["dim"] for r in rows)))
    for r in rows[:2]:
        print("-" * 66)
        print("  [%s] %s" % (r["dim"], r["q"][:90]))
        print("  验证:", r["verify_note"])


if __name__ == "__main__":
    raise SystemExit(main())
