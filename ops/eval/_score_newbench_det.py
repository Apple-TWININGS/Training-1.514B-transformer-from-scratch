# -*- coding: utf-8 -*-
"""新题集 deterministic 判分：reasoning 10 题（最终答案）+ code 10 题（输出/功能/SQL/安全）。

用法：
  python ops/eval/_score_newbench_det.py \
     --answers .cache/newbench_raw228500.jsonl:raw228500 \
     --answers .cache/newbench_v2_allkeep.jsonl:sft228500_v2_allkeep \
     --out .cache/newbench_det.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

REASON_RULES = {
    21: [r"27\s*/\s*80", r"0\.3375", r"33\.75\s*%"],
    22: [r"20\s*年"],
    23: [r"40\s*(?:克|g|G)"],
    24: [r"40\s*(?:公里|千米|km|KM)"],
    25: [r"小张"],
    26: [r"9\s*(?:人|名|个)"],
    27: [r"162"],
    28: [r"40\s*(?:种|个)"],
    29: [r"58"],
    30: [r"3\s*/\s*10", r"0\.3\b", r"30\s*%"],
}


def extract_code(ans: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", ans, re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"(def\s+\w+\s*\(.*)", ans, re.S)
    if m:
        return m.group(1).strip()
    return ans.strip()


def run_py(code: str, tail: str, timeout: int = 6):
    src = code + "\n\n" + tail + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(src)
        p = f.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return None
        for line in reversed(r.stdout.strip().splitlines()):
            try:
                return json.loads(line)
            except Exception:
                continue
        return None
    except Exception:
        return None
    finally:
        try:
            pathlib.Path(p).unlink()
        except Exception:
            pass


def test_function(ans: str, fname: str, cases: list, tail_expr: str):
    code = extract_code(ans)
    if "def " + fname not in code:
        return False, "no_def"
    tail = (
        "import json\n"
        f"tests = {json.dumps(cases, ensure_ascii=False)}\n"
        "res=[]\n"
        "for args, exp in tests:\n"
        f"    try: got = {fname}(*args)\n"
        "    except Exception as e: got = 'ERR:' + type(e).__name__\n"
        "    res.append([got, exp])\n"
        "print(json.dumps({'ok': all(str(g)==str(e) or g==e for g,e in res), 'res': res}, ensure_ascii=False))\n"
    )
    out = run_py(code, tail)
    if not isinstance(out, dict):
        return False, "exec_fail"
    return bool(out.get("ok")), ("ok" if out.get("ok") else str(out.get("res"))[:120])


def test_sql(ans: str):
    m = re.search(r"```(?:sql)?\s*\n(.*?)```", ans, re.S)
    sql = m.group(1).strip() if m else ""
    if not sql:
        m = re.search(r"(SELECT[\s\S]+?)(?:;|$)", ans, re.I)
        sql = (m.group(1).strip() + ";") if m else ""
    if not sql:
        return False, "no_sql"
    code = (
        "import sqlite3, json\n"
        "con=sqlite3.connect(':memory:'); cur=con.cursor()\n"
        "cur.execute('create table inv5(k text, bref text, cents int, dt text)')\n"
        "cur.executemany('insert into inv5 values (?,?,?,?)', ["
        "('1','B1',100,'2025-01-05'),('2','B2',200,'2025-03-01'),('3','B1',50,'2025-06-01'),"
        "('4','B2',300,'2024-12-31'),('5','B3',10,'2025-02-02'),('6','B3',5,'2026-01-01')])\n"
        f"cur.execute({sql!r})\n"
        "rows=[list(r) for r in cur.fetchall()]\n"
        "print(json.dumps({'rows': rows}, ensure_ascii=False))\n"
    )
    out = run_py(code, "")
    if not isinstance(out, dict):
        return False, "sql_fail"
    exp = [["B2", 200], ["B1", 150], ["B3", 10]]
    return out.get("rows") == exp, str(out.get("rows"))[:120]


def score_reasoning(qid: int, ans: str) -> bool:
    return any(re.search(p, ans) for p in REASON_RULES[qid])


def score_code(qid: int, ans: str):
    if qid == 61:
        return bool(re.search(r"\b20\b", ans)), "20"
    if qid == 62:
        ok = ("sort" in ans) and any(k in ans for k in ["删", "去掉", "移除", "移除排序", "不要", "删除"])
        return ok, "sort+remove"
    if qid == 63:
        return test_function(ans, "same_bag", [(("rescue", "Secure "), True), (("abc", "cba"), True), (("a", "b"), False), (("abc", "abcd"), False), (("Ab C", "c a b"), True)], "")
    if qid == 64:
        return test_function(ans, "deputy", [(([3, 1, 3, 2],), 2), (([5],), None), (([],), None), (([1, 1],), None), (([2, 1, 2],), 1), (([10, 9, 9, 8],), 9)], "")
    if qid == 65:
        ok = bool(re.search(r"\[\s*5\s*,\s*6\s*,\s*7\s*\]", ans)) and ("True" in ans)
        return ok, "[5,6,7]+True"
    if qid == 66:
        return test_sql(ans)
    if qid == 67:
        return test_function(ans, "compact", [(([0, 4, 0, 7, 9],), [4, 7, 9, 0, 0]), (([1, 2],), [1, 2]), (([0, 0, 0],), [0, 0, 0]), (([0],), [0]), (([2, 0, 1],), [2, 1, 0])], "")
    if qid == 68:
        ok = all(re.search(p, ans) for p in [r"['\"]e['\"]\s*,\s*2", r"['\"]p['\"]\s*,\s*3", r"['\"]r['\"]\s*,\s*1"])
        return bool(ok), "e2 p3 r1"
    if qid == 69:
        return test_function(ans, "fuse", [(([[2, 5], [1, 4], [9, 11]],), [[1, 5], [9, 11]]), (([[1, 3], [2, 6], [8, 10], [15, 18]],), [[1, 6], [8, 10], [15, 18]]), (([],), []), (([[1, 2]],), [[1, 2]]), (([[5, 6], [1, 2]],), [[1, 2], [5, 6]])], "")
    if qid == 70:
        ok = ("命令注入" in ans or "注入" in ans) and any(k in ans for k in ["subprocess", "shell=False", "shell = False", "白名单", "列表", "参数列表"])
        return ok, "注入+subprocess/white-list"
    return False, "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True)
    ap.add_argument("--questions", default=str(ROOT / "docs/bench/bench_new_20261216.jsonl"))
    ap.add_argument("--out", default=str(ROOT / ".cache/newbench_det.json"))
    a = ap.parse_args()
    qs = {x["id"]: x for x in (json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip())}
    report = {}
    for spec in a.answers:
        path, name = spec.rsplit(":", 1)
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        ans = {qs_key: r.get("a", "") for r in rows for qs_key in [None]}
        # answer files store q/a; map by q text
        byq = {r.get("q", ""): r.get("a", "") for r in rows}
        res = {"reasoning": [], "code": []}
        for qid in range(21, 31):
            ans = byq.get(qs[qid]["q"], "")
            res["reasoning"].append({"id": qid, "ok": score_reasoning(qid, ans)})
        for qid in range(61, 71):
            ans = byq.get(qs[qid]["q"], "")
            ok, note = score_code(qid, ans)
            res["code"].append({"id": qid, "ok": bool(ok), "note": note})
        r_ok = sum(1 for x in res["reasoning"] if x["ok"])
        c_ok = sum(1 for x in res["code"] if x["ok"])
        report[name] = {"reasoning": r_ok, "code": c_ok, "reasoning_ids": [x["id"] for x in res["reasoning"] if x["ok"]],
                        "code_ids": [x["id"] for x in res["code"] if x["ok"]], "items": res}
        print(f"{name}: reasoning_det={r_ok}/10 code_det={c_ok}/10  R={report[name]['reasoning_ids']} C={report[name]['code_ids']}")
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
