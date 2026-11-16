"""代码执行反馈：从 TACO 造三类 SFT 样本（2026-11-16）

流程（对每题）：
  1. 读 TACO 的题面 / 参考解 / 测试（inputs+outputs 或 fn_name+调用）
  2. 用本机的 0.5B 臂生成 N 个候选解（它大概率写错 —— 这正是我们要的"错解"分布）
  3. 在沙箱里跑测试，记录：通过数/总数、第一个失败用例、异常类型
  4. 产出三类样本：
     a. 修复类：<题面> + <错解> + <报错>  → <参考解>
     b. 自检类：<题面> → <参考解> + <自检记录（跑过的用例数、结果）>
     c. 拒答类：<题面> → "这类题我不会，上次在 X 上失败"
  5. 落盘 jsonl

用法：
  python ops/sft/_build_code_exec.py --n-problems 200 --attempts 6 --model /root/.../ms5.pt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time

import pyarrow.parquet as pq

TACO_DIR = pathlib.Path("/root/autodl-tmp/datasets/taco")
OUT_DIR = pathlib.Path("/root/autodl-tmp/sft/code_exec")

RUNNER = r"""
import json, sys, io, contextlib


def norm(x):
    if not isinstance(x, str):
        x = str(x)
    lines = [ln.rstrip() for ln in x.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def as_text(x):
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return "\n".join(as_text(v) for v in x)
    if isinstance(x, dict):
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def call_fn(fn, inp):
    if isinstance(inp, dict):
        return fn(**inp)
    if isinstance(inp, (list, tuple)):
        try:
            return fn(*inp)
        except TypeError:
            return fn(inp)
    return fn(inp)


def match(got, exp):
    if got == exp:
        return True
    if isinstance(exp, (int, float)) and isinstance(got, (int, float)):
        return abs(float(got) - float(exp)) < 1e-6
    return norm(str(got)) == norm(as_text(exp))


def run_one(src, cases, fn_name):
    out = []
    for inp, exp in cases:
        g = {"__name__": "__main__"}
        try:
            if fn_name:
                exec(compile(src, "<sol>", "exec"), g)
                fn = g.get(fn_name)
                if not callable(fn):
                    out.append({"ok": False, "err": "no_fn", "got": ""})
                    continue
                got = call_fn(fn, inp)
                out.append({"ok": match(got, exp), "err": "", "got": str(got)[:200]})
            else:
                buf = io.StringIO()
                old_in, old_out = sys.stdin, sys.stdout
                sys.stdin = io.StringIO(as_text(inp))
                try:
                    with contextlib.redirect_stdout(buf):
                        exec(compile(src, "<sol>", "exec"), g)
                finally:
                    sys.stdin, sys.stdout = old_in, old_out
                out.append({"ok": match(buf.getvalue(), exp), "err": "",
                            "got": norm(buf.getvalue())[:200]})
        except Exception as e:
            out.append({"ok": False, "err": type(e).__name__ + ": " + str(e)[:120], "got": ""})
    return out


if __name__ == "__main__":
    req = json.load(open(sys.argv[1], encoding="utf-8"))
    print(json.dumps(run_one(req["src"], req["cases"], req["fn_name"])))
"""

SAFE_PRELUDE = "import sys\nsys.setrecursionlimit(10000)\n"


def load_problems(limit: int) -> list[dict]:
    rows = []
    for pq_file in sorted(TACO_DIR.glob("train-*.parquet")):
        tbl = pq.read_table(pq_file, columns=["question", "solutions", "input_output",
                                              "difficulty", "source", "url"])
        d = tbl.to_pylist()
        for r in d:
            try:
                io_ = json.loads(r["input_output"]) if r["input_output"] else {}
                sols = json.loads(r["solutions"]) if r["solutions"] else []
            except Exception:
                continue
            inputs, outputs = io_.get("inputs") or [], io_.get("outputs") or []
            if not sols or not inputs or len(inputs) != len(outputs):
                continue
            rows.append({
                "question": r["question"][:4000],
                "ref": sols[0],
                "cases": [[i, o] for i, o in zip(inputs[:8], outputs[:8])],
                "fn_name": io_.get("fn_name"),
                "difficulty": r["difficulty"],
                "source": r["source"],
                "url": r["url"],
            })
            if len(rows) >= limit:
                return rows
    return rows


def run_tests(src: str, cases: list, fn_name: str | None, timeout: float = 15.0) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        (td / "runner.py").write_text(RUNNER, encoding="utf-8")
        req = {"src": SAFE_PRELUDE + src, "cases": cases, "fn_name": fn_name}
        (td / "req.json").write_text(json.dumps(req), encoding="utf-8")
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, str(td / "runner.py"), str(td / "req.json")],
                               capture_output=True, timeout=timeout, text=True)
        except subprocess.TimeoutExpired:
            return {"pass": 0, "total": len(cases), "err": "Timeout", "got": ""}
        dt = time.time() - t0
        if p.returncode != 0:
            return {"pass": 0, "total": len(cases), "err": (p.stderr or "crash")[:160], "got": ""}
        try:
            res = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            return {"pass": 0, "total": len(cases), "err": "bad-output", "got": ""}
        ok = sum(1 for x in res if x["ok"])
        first_bad = next((x for x in res if not x["ok"]), None)
        return {"pass": ok, "total": len(res), "err": (first_bad or {}).get("err", ""),
                "got": (first_bad or {}).get("got", ""), "secs": round(dt, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-problems", type=int, default=200)
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--model", default="/root/autodl-tmp/ckpt_arms500/armB_S16_B200k_ms5.pt")
    ap.add_argument("--out", default=str(OUT_DIR / "code_exec_pilot.jsonl"))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    problems = load_problems(args.n_problems)
    print(f"TACO 可用题 {len(problems)}（fn_name 类 {sum(1 for p in problems if p['fn_name'])}）")

    rows, stats = [], {"problems": 0, "attempts": 0, "pass": 0, "err": {}}
    for i, p in enumerate(problems, 1):
        stats["problems"] += 1
        #: 参考解自检（确认测试可用）
        ref = run_tests(p["ref"], p["cases"], p["fn_name"])
        stats["attempts"] += 1
        if ref["pass"] == ref["total"]:
            stats["pass"] += 1
            rows.append({
                "prompt": f"问：{p['question'][:1500]}\n请写出完整可运行的 Python 代码。\n答：",
                "answer": p["ref"],
                "tag": "code_exec_selfcheck",
                "meta": {"tests": ref["total"], "source": p["source"], "url": p["url"]},
            })
        if i % 25 == 0:
            print(f"  {i}/{len(problems)} · 参考解通过 {stats['pass']}", flush=True)

    out = pathlib.Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n✅ {out.name}: {len(rows)} 条 · {out.stat().st_size/1e6:.2f} MB")
    print(f"   参考解自检通过 {stats['pass']}/{stats['problems']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
