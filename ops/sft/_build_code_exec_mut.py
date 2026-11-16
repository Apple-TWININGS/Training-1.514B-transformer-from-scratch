"""代码执行反馈 · 变异注入版（并行，2026-11-16）

不生成「错解」，而是对参考解做确定性变异，跑到失败为止：
  · 不用 GPU、可复现
  · 错误真实（人类常犯的错）+ 报错是**真跑出来**的

每道题产出：
  a. 修复类：<题面> + <变异后的错解> + <真实报错>  → 参考解
  b. 自检类：<题面> → 参考解 + 自检记录

用法：
  EXEC_WORKERS=12 python ops/sft/_build_code_exec_mut.py --n-problems 26443 --max-mutants 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import re
import sys

sys.path.insert(0, "/root/repo")
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("bce", "/root/repo/ops/sft/_build_code_exec.py")
bce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bce)  # noqa: PLC0415

OUT_DIR = pathlib.Path("/root/autodl-tmp/sft/code_exec")
MAX_MUTANTS = 3


# ── 变异算子 ────────────────────────────────────────────────
def _bump_number(src: str, delta: int = 1) -> str | None:
    nums = [m for m in re.finditer(r"(?<![\w.])(\d+)(?![\w.])", src)
            if int(m.group(1)) > 0 and len(m.group(1)) <= 4]
    if not nums:
        return None
    m = nums[len(nums) // 2]
    v = int(m.group(1)) + delta
    if v < 0:
        return None
    return src[:m.start()] + str(v) + src[m.end():]


def _swap_cmp(src: str) -> str | None:
    for a, b in (("<=", "<"), (">=", ">"), ("<", "<="), (">", ">="), ("==", "!=")):
        i = src.find(a)
        if i >= 0:
            return src[:i] + b + src[i + len(a):]
    return None


def _swap_arith(src: str) -> str | None:
    for a, b in ((" + ", " - "), (" - ", " + "), (" * ", " // ")):
        i = src.find(a)
        if i >= 0:
            return src[:i] + b + src[i + len(a):]
    return None


def _range_bound(src: str) -> str | None:
    m = re.search(r"range\((.+?)\)", src)
    if not m:
        return None
    inner = m.group(1)
    if "+ 1" in inner:
        return src[:m.start()] + f"range({inner.replace(' + 1', '')})" + src[m.end():]
    return src[:m.start()] + f"range({inner} + 1)" + src[m.end():]


def _bool_flip(src: str) -> str | None:
    for a, b in (("True", "False"), ("False", "True")):
        i = src.find(a)
        if i >= 0:
            return src[:i] + b + src[i + len(a):]
    return None


MUTATORS = [("num+1", _bump_number), ("num-1", lambda s: _bump_number(s, -1)),
            ("lt->le", _swap_cmp), ("plus->minus", _swap_arith),
            ("range-bound", _range_bound), ("bool-flip", _bool_flip)]


def _mutate_one(p: dict) -> tuple[list[dict], int, int]:
    """worker：返回 (样本, 参考解通过 0/1, 变异失败数)

    2026-11-16：整段 try/except —— 个别题的数据结构会让沙箱抛 TypeError，
    不能因为一条坏数据把 26k 的全量任务打断（第一次跑就是这么挂的）。
    """
    try:
        return _mutate_inner(p)
    except Exception:
        return [], 0, 0


def _mutate_inner(p: dict) -> tuple[list[dict], int, int]:
    out: list[dict] = []
    cases = p["cases"][:4]
    ref = bce.run_tests(p["ref"], cases, p["fn_name"])
    if ref["pass"] != ref["total"]:
        return out, 0, 0
    out.append({
        "prompt": f"问：{p['question'][:1500]}\n请写出完整可运行的 Python 代码。\n答：",
        "answer": p["ref"],
        "tag": "code_exec_selfcheck",
        "meta": {"tests": ref["total"], "source": p["source"], "url": p["url"]},
    })
    made = mf = 0
    for name, fn in MUTATORS:
        if made >= MAX_MUTANTS:
            break
        try:
            mut = fn(p["ref"])
        except Exception:
            mut = None
        if not mut or mut == p["ref"]:
            continue
        r = bce.run_tests(mut, cases, p["fn_name"])
        if r["pass"] == r["total"]:
            continue
        mf += 1
        made += 1
        why = r["err"] or (f"输出不符（首例期望 {cases[0][1][:60]!r}，实际 {r['got'][:60]!r}）")
        out.append({
            "prompt": (f"问：{p['question'][:1200]}\n\n下面这段代码没有通过测试：\n```python\n"
                       f"{mut[:1200]}\n```\n\n报错/失败信息：{why[:300]}\n\n"
                       f"请给出修正后的完整代码。\n答："),
            "answer": p["ref"],
            "tag": "code_exec_repair",
            "meta": {"mutation": name, "err": why[:120], "source": p["source"], "url": p["url"]},
        })
    return out, 1, mf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-problems", type=int, default=200)
    ap.add_argument("--max-mutants", type=int, default=3)
    ap.add_argument("--out", default=str(OUT_DIR / "code_exec_mut.jsonl"))
    args = ap.parse_args()
    global MAX_MUTANTS
    MAX_MUTANTS = args.max_mutants

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    problems = bce.load_problems(args.n_problems)
    print(f"题目 {len(problems)} · 进程 {os.environ.get('EXEC_WORKERS', '12')}", flush=True)

    rows: list[dict] = []
    ok_ref = mut_fail = 0
    workers = int(os.environ.get("EXEC_WORKERS", "12"))
    with mp.Pool(workers) as pool:
        for i, (res, okf, mf) in enumerate(
                pool.imap_unordered(_mutate_one, problems, chunksize=16), 1):
            rows.extend(res)
            ok_ref += okf
            mut_fail += mf
            if i % 500 == 0:
                print(f"  {i}/{len(problems)} · 参考解通过 {ok_ref} · 变异失败 {mut_fail}",
                      flush=True)

    #: 全局去重
    seen, uniq = set(), []
    for r in rows:
        h = hashlib.md5((r["prompt"] + r["answer"]).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        uniq.append(r)

    out = pathlib.Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = sum(1 for r in uniq if r["tag"].endswith("repair"))
    print(f"\n✅ {out.name}: {len(uniq)} 条（修复 {rep} · 自检 {len(uniq)-rep}）· "
          f"{out.stat().st_size/1e6:.1f} MB")
    print(f"   参考解可用 {ok_ref}/{len(problems)} · 变异失败样本 {mut_fail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
