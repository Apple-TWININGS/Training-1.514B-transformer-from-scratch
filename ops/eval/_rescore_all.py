# -*- coding: utf-8 -*-
"""修题（1123b）之后**离线重判所有已存答卷**（不重新推理），输出每个模型的总分与 12 维。

为什么可以离线：改的是答案键/检查器，答卷文本没变；regex 判据是确定性的。
输入：/root/autodl-tmp/{eval,eval_hf,api_runs}/*.jsonl
输出：/root/autodl-tmp/eval/rescore_1123b.json
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, "/root/repo")
from research.bench_judge import judge_item  # noqa: E402

SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative",
        "code", "fmt", "agent", "domain", "english", "translation"]

bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it

DIRS = [
    (pathlib.Path("/root/autodl-tmp/eval"), ("*_610_v3.jsonl",), "eval"),
    (pathlib.Path("/root/autodl-tmp/eval_hf"), ("*_610_v3.jsonl",), "eval_hf"),
    (pathlib.Path("/root/autodl-tmp/api_runs"), ("*_610_raw.jsonl",), "api_runs"),
]

out = {}
for d, pats, tag in DIRS:
    if not d.is_dir():
        continue
    for pat in pats:
        for f in sorted(d.glob(pat)):
            name = f.name.split("_610")[0]
            if name in out:
                continue
            rows = []
            if tag == "api_runs":
                rows = [json.loads(l) for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
            else:
                for suite in ("v3", "tool", "supp"):
                    p = d / ("%s_610_%s.jsonl" % (name, suite))
                    if not p.is_file():
                        continue
                    for l in p.read_text(encoding="utf-8-sig").splitlines():
                        if not l.strip():
                            continue
                        r = json.loads(l)
                        r["suite"] = suite
                        rows.append(r)
            tot, dims, by_suite, n = 0, {k: 0 for k in DIMS}, {}, 0
            for r in rows:
                suite = str(r.get("suite") or "v3")
                qid = int(r.get("qid") or 0)
                it = bench.get((suite, qid))
                if it is None:
                    continue
                ans = str(r.get("text") or "")
                ok = bool(judge_item(it, ans).get("ok"))
                n += 1
                tot += ok
                by_suite[suite] = by_suite.get(suite, 0) + ok
                dim = str(it.get("dim") or r.get("dim") or "")
                if dim in dims:
                    dims[dim] += ok
            out[name] = {"n": n, "total": tot, "dims": dims, "by_suite": by_suite, "tag": tag}
            print(f"{name:26s} {tot:>4}/{n}  v3={by_suite.get('v3',0)} "
                  f"tool={by_suite.get('tool',0)} supp={by_suite.get('supp',0)}", flush=True)

pathlib.Path("/root/autodl-tmp/eval/rescore_1123b.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("WROTE rescore_1123b.json", len(out), "models")
