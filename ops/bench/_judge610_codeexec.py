# -*- coding: utf-8 -*-
"""610 代码维「真执行」重判：把 25 道代码题按执行结果判分（替代 keyword 判据）。

支持输入：
  --answers <file>[:name] ...   610 答卷（jsonl，字段 suite/qid/text 或 qid/text）
用法示例：
  python ops/bench/_judge610_codeexec.py --answers .cache/v3sft_610.jsonl:v3 \\
      --answers .cache/v4sft_610.jsonl:v4 --out docs/bench/codeexec-20261209.json
"""
from __future__ import annotations
import argparse, json, pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TESTS = json.loads((ROOT / "docs/bench/code_tests.json").read_text(encoding="utf-8"))

FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.S)
THINK = re.compile(r"<(?:think|/think|｜end▁of▁thinking｜)[^>]*>", re.I)


def clean(text: str) -> str:
    t = text or ""
    t = re.sub(r"^.*?(?:</think>|<｜end▁of▁thinking｜>)", "", t, flags=re.S)
    blocks = FENCE.findall(t)
    return blocks[-1] if blocks else t


def candidates(text: str) -> list[str]:
    t = clean(text).strip()
    out = [t]
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    out += lines[::-1][:6]
    return [x for x in out if x]


def extract_defs(text: str, names: list[str]) -> str:
    t = clean(text)
    blocks = re.findall(r"^def\s+\w+\s*\(.*?(?=^def\s|\Z)", t, flags=re.S | re.M)
    if blocks:
        return "\n".join(b.rstrip() + "\n" for b in blocks)
    # 尝试整段（可能包含 import）
    return t


def run(code: str, timeout: float = 5.0) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "t.py"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(p)], capture_output=True, timeout=timeout, text=True)
            return r.returncode == 0
        except Exception:
            return False


def judge_item(qid: str, answer: str) -> bool:
    spec = TESTS.get(str(qid))
    if not spec:
        return False
    kind, tmpl = spec.get("kind"), spec.get("code", "")
    if kind == "expr":
        for c in candidates(answer):
            c1 = c.rstrip("`").strip()
            if run(tmpl.replace("(EXPR)", c1)):
                return True
        return False
    if kind == "func":
        body = extract_defs(answer, spec.get("names") or [])
        if not body.strip():
            return False
        return run(body + "\n" + tmpl)
    if kind == "snippet":
        for c in candidates(answer):
            if run(c):
                return True
        return False
    if kind == "stdout":
        expect = (spec.get("expect") or "").strip()
        for c in candidates(answer):
            with tempfile.TemporaryDirectory() as d:
                p = pathlib.Path(d) / "t.py"
                p.write_text(c, encoding="utf-8")
                try:
                    r = subprocess.run([sys.executable, str(p)], capture_output=True, timeout=5, text=True)
                    if r.returncode == 0 and r.stdout.strip() == expect:
                        return True
                except Exception:
                    pass
        return False
    return False


def load_rows(path: pathlib.Path) -> dict:
    rows = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        qid = d.get("qid")
        if qid is None:
            continue
        rows[str(qid)] = d.get("text") or d.get("ans") or ""
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True, help="path[:name]")
    ap.add_argument("--out", default="docs/bench/codeexec-20261209.json")
    args = ap.parse_args()
    results = {}
    for spec in args.answers:
        path_s, _, name = spec.rpartition(":")
        if not path_s:
            path_s, name = name, pathlib.Path(name).stem
        p = pathlib.Path(path_s)
        if not p.exists():
            print("skip missing", p)
            continue
        rows = load_rows(p)
        passed = []
        for qid in TESTS:
            if str(qid) not in rows:
                continue
            if judge_item(qid, rows[str(qid)]):
                passed.append(str(qid))
        results[name] = {"n": len(TESTS), "pass": len(passed), "rate": len(passed) / len(TESTS), "qids": passed}
        print(f"{name:22s} {len(passed):2d}/{len(TESTS)} = {len(passed)/len(TESTS):.0%}")
    out = ROOT / args.out
    out.write_text(json.dumps({"tests": str(ROOT / 'docs/bench/code_tests.json'), "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
