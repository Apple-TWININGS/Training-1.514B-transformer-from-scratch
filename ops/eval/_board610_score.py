# -*- coding: utf-8 -*-
"""用 **榜单口径 v5.6+patch+key1123b** 给一份 _board610_run.py 生成的答卷判分（本地、纯规则、0 成本）。

与 `_judge610_batch.py` 的区别：
  · 本脚本复用 `dist/judge_v5/judge.py`（榜单同一实现，规则判分）；
  · 前者是 judge v5（DeepSeek API、0/1 语义判），只用于筛查/跨判据对照，**不能入榜**。

用法：
  python ops/eval/_board610_score.py --answers board/v10_610.jsonl --name v10
输出：一行 JSON（总分/分卷/分维），可直接写进 board610.json。
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys


def load_bench(repo: pathlib.Path, version: str = "v1") -> dict:
    bench = {}
    specs = [("v3", repo / "docs/bench/bench300-v3-1123.json", True),
             ("tool", repo / "dist/20261122/bench/tool_125.json", False),
             ("supp", repo / "dist/20261122/bench/supp_200.json", False)]
    for suite, p, skip_agent in specs:
        if not p.is_file():
            p = repo / "docs/_archive-610-20261123" / p.relative_to(repo)
        items = json.loads(p.read_text(encoding="utf-8"))
        for it in items:
            if skip_agent and it.get("dim") == "agent":
                continue
            if version in ("v2", "v3", "v3en") and suite == "supp" and it.get("dim") == "domain":
                continue
            bench[(suite, int(it["id"]))] = it
    if version in ("v2", "v3", "v3en"):
        gp = repo / "docs/bench" / ("general140_v24.jsonl" if version == "v2"
                                     else "general140_v25.jsonl")
        for line in gp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                bench[("supp", int(it["id"]))] = it
    if version == "v3en":
        rp = repo / "docs/bench/translation_en_replace6.jsonl"
        for line in rp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                bench[("supp", int(it["id"]))] = it
    return bench


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default=None, help="落盘路径（UTF-8 JSON）；不传只打印")
    ap.add_argument("--core-exclude", default="domain",
                    help="comma-separated dims excluded from the core score (default: domain)")
    ap.add_argument("--bench-version", choices=["v1", "v2", "v3", "v3en"], default="v1",
                    help="v1 = original 610; v2 = 610-core + general140_v24 (hard); "
                         "v3 = 610-core + general140_v25 (balanced); "
                         "v3en = v3 with the 6 Indonesian translation items replaced by English items")
    ap.add_argument("--judge-dir", default="dist/judge_v5",
                    help="judge implementation directory (default: historical v5)")
    a = ap.parse_args()
    repo = pathlib.Path(a.repo).resolve()
    sys.path.insert(0, str(repo / a.judge_dir))
    from judge import judge_code, judge_item  # noqa: E402

    bench = load_bench(repo, a.bench_version)
    rows = [json.loads(l) for l in pathlib.Path(a.answers).open(encoding="utf-8") if l.strip()]
    by_suite = collections.defaultdict(lambda: [0, 0])
    by_dim = collections.defaultdict(lambda: [0, 0])
    #: 小分（部分分）：judge 的 rate = 未被点名判据的比例；逐题累加
    by_suite_p = collections.defaultdict(lambda: [0.0, 0])
    by_dim_p = collections.defaultdict(lambda: [0.0, 0])
    missing = 0
    for r in rows:
        key = (r["suite"], int(r["qid"]))
        it = bench.get(key)
        if it is None:
            missing += 1
            continue
        #: code 维是**执行判据**（跑 bench/code_tests.json 的 assert），只验语法会把空壳判满分
        if (r.get("dim") or it.get("dim")) == "code":
            v = judge_code(it, r["text"])
        else:
            v = judge_item(it, r["text"])
        ok = 1 if (v.get("ok") if isinstance(v, dict) else bool(v)) else 0
        rate = float(v.get("rate", ok)) if isinstance(v, dict) else float(ok)
        by_suite[r["suite"]][0] += ok
        by_suite[r["suite"]][1] += 1
        by_dim[r.get("dim") or it.get("dim") or "?"][0] += ok
        by_dim[r.get("dim") or it.get("dim") or "?"][1] += 1
        by_suite_p[r["suite"]][0] += rate
        by_suite_p[r["suite"]][1] += 1
        by_dim_p[r.get("dim") or it.get("dim") or "?"][0] += rate
        by_dim_p[r.get("dim") or it.get("dim") or "?"][1] += 1
    total = sum(x[0] for x in by_suite.values())
    n = sum(x[1] for x in by_suite.values())
    core_excl = {d.strip() for d in a.core_exclude.split(",") if d.strip()}
    core_ok = sum(v[0] for k, v in by_dim.items() if k not in core_excl)
    core_n = sum(v[1] for k, v in by_dim.items() if k not in core_excl)
    partial_total = sum(x[0] for x in by_suite_p.values())
    _jd = a.judge_dir.rstrip("/\\").replace("\\", "/")
    if _jd.endswith("judge_v5"):
        _judge_name = "v5.6+patch+key1123b"
    elif _jd.endswith("judge_v5_strict"):
        _judge_name = "judge_v5_strict (rule; 4 leniencies removed)"
    elif _jd.endswith("judge_v6"):
        _judge_name = "v6 (translation/tool fixes)"
    else:
        _judge_name = f"custom ({_jd})"
    out = {"name": a.name or pathlib.Path(a.answers).stem,
           "judge": _judge_name,
           "judge_dir": a.judge_dir, "n": n, "total": total,
           "rate": round(100.0 * total / max(1, n), 1),
           "suites": {k: {"ok": v[0], "n": v[1]} for k, v in by_suite.items()},
           "dims": {k: {"ok": v[0], "n": v[1]} for k, v in sorted(by_dim.items())},
           "partial_total": round(partial_total, 1),
           "partial_rate": round(100.0 * partial_total / max(1, n), 1),
           "dims_partial": {k: {"score": round(v[0], 1), "n": v[1]}
                            for k, v in sorted(by_dim_p.items())},
           "core": {"exclude_dims": sorted(core_excl), "ok": core_ok, "n": core_n,
                    "rate": round(100.0 * core_ok / max(1, core_n), 1)},
           "missing_bench_keys": missing}
    line = json.dumps(out, ensure_ascii=False)
    print(line)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
