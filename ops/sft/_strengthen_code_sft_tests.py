# -*- coding: utf-8 -*-
"""给旧数据（legacy_fixed）补**独立**边界用例：用第二轮 LLM 只看题面出新用例，跑不过就丢。

旧数据的 tests 来自题面示例（或答案自测），覆盖偏薄；这一步把每条再补 4 条独立用例，
全部执行通过才保留，让「测试是否真覆盖」的抽检更硬。

用法：
    python ops/sft/_strengthen_code_sft_tests.py --in .cache/code_sft_v2/legacy_fixed.jsonl \
        --out .cache/code_sft_v2/legacy_strong.jsonl --workers 8 --sample 200
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402
import _gen_code_sft_v2 as G  # noqa: E402

LOCK = threading.Lock()
ST = {"in": 0, "kept": 0, "drop_hidden": 0, "noval": 0, "n_lt2": 0, "n_runfail": 0}


def bump(k, n=1):
    with LOCK:
        ST[k] += n


def code_of(rec: dict) -> str:
    m = re.search(r"```python\s*\n(.*?)```", rec["a"], re.S)
    return m.group(1).rstrip() if m else ""


def name_of(rec: dict, code: str) -> str:
    m = re.match(r"^(\S+)\n\n```", rec["a"])
    q = rec["q"]
    mm = re.search(r"(?:def\s+)?([a-z_][a-z0-9_]*)\s*\(", q)
    defs = re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", code, re.M)
    if defs:
        for d in defs:
            if d == (mm.group(1) if mm else ""):
                return d
        return defs[-1]
    return ""


def process(chunk: list[dict]) -> list[dict]:
    cands = []
    for rec in chunk:
        bump("in")
        code = code_of(rec)
        name = name_of(rec, code)
        try:
            ast.parse(code)
        except SyntaxError:
            bump("noval")
            continue
        if not code or not name:
            bump("noval")
            continue
        cands.append({"rec": rec, "code": code, "name": name,
                      "desc": rec["q"].split("\n")[0][:160],
                      "sig": "def " + name + "(...)", "tests": rec["tests"]})
    if not cands:
        return []
    #: 一次调用覆盖整批（只看题面）
    arr = L.parse_json_array(L.llm(G.prompt_hidden_multi(
        [{"name": c["name"], "desc": c["desc"], "sig": c["sig"]} for c in cands], "python")))
    out = []
    for i, c in enumerate(cands):
        got = arr[i] if i < len(arr) and isinstance(arr[i], dict) else {}
        hidden = G.py_tests(c["name"], G.ex_pairs(got.get("hidden")))
        if len(hidden) < 1:
            bump("n_lt2")
            bump("drop_hidden")
            continue
        if not L.run_python(c["code"], hidden)["ok"]:
            bump("n_runfail")
            bump("drop_hidden")
            continue
        rec = dict(c["rec"])
        rec["tests"] = list(dict.fromkeys(list(rec["tests"]) + hidden))
        out.append(rec)
        bump("kept")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(L.ROOT / ".cache/code_sft_v2/legacy_fixed.jsonl"))
    ap.add_argument("--out", default=str(L.ROOT / ".cache/code_sft_v2/legacy_strong.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()
    L.api_key()
    rows = [json.loads(ln) for ln in Path(args.inp).open(encoding="utf-8") if ln.strip()]
    if args.sample:
        random.Random(7).shuffle(rows)
        rows = rows[:args.sample]
    print(f"输入 {len(rows)} 条", flush=True)
    chunks = [rows[i:i + 5] for i in range(0, len(rows), 5)]
    t0 = time.time()
    fh = open(args.out, "a", encoding="utf-8")
    #: 断点续跑：已写出的按 q 去重
    done = set()
    if Path(args.out).exists():
        for ln in Path(args.out).open(encoding="utf-8"):
            try:
                done.add(json.loads(ln)["q"])
            except Exception:  # noqa: BLE001
                pass
    chunks = [[r for r in ch if r["q"] not in done] for ch in chunks]
    chunks = [ch for ch in chunks if ch]
    print(f"待处理 chunk {len(chunks)}", flush=True)
    with __import__("concurrent.futures", fromlist=["x"]).ThreadPoolExecutor(
            max_workers=args.workers) as ex:
        for k, res in enumerate(ex.map(process, chunks)):
            for rec in res:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if k % 10 == 0:
                print(f"[{time.time() - t0:.0f}s] {k + 1}/{len(chunks)} {ST}", flush=True)
    fh.close()
    print("done", ST, "api:", L.stats_snapshot(), flush=True)


if __name__ == "__main__":
    main()
