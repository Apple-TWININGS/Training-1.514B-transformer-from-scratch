# -*- coding: utf-8 -*-
"""Aggregate V11 MBPP-sanitized + BFCL-v3-simple raw result jsonls into summary JSON.

Usage (local):
  python ops/eval/_mbpp_bfcl_report.py --dir .cache/external_mbpp_bfcl/out \
      --data-dir .cache/external_mbpp_bfcl/data --out-json summary.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import os


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
    return rows


def merge(paths):
    by_key = {}
    for p in paths:
        for r in load_jsonl(p):
            by_key.setdefault(r["key"], r)
    return by_key


_BUILTINS = {
    "set", "len", "list", "tuple", "sorted", "str", "int", "float", "bool",
    "range", "sum", "min", "max", "abs", "round", "all", "any", "enumerate",
    "zip", "map", "filter", "print", "type", "isinstance", "ord", "chr", "pow",
    "divmod", "reversed", "dict", "frozenset", "bytes", "bin", "hex", "oct",
    "complex", "open", "super", "object", "Exception", "ValueError", "TypeError",
    "KeyError", "IndexError", "ZeroDivisionError", "AssertionError", "callable",
    "hash", "id", "iter", "next", "repr", "format", "getattr", "setattr",
}


def tested_call_names(test_list):
    names = set()
    for t in test_list:
        try:
            tree = ast.parse(t)
        except Exception:  # noqa: BLE001
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id not in _BUILTINS:
                    names.add(node.func.id)
    return names


def defined_names(code):
    try:
        tree = ast.parse(code)
    except Exception:  # noqa: BLE001
        return None
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def stats(vals):
    vals = sorted(vals)
    if not vals:
        return {}
    n = len(vals)
    return {"sum": round(sum(vals), 2), "mean": round(sum(vals) / n, 2),
            "p50": vals[n // 2], "p90": vals[min(n - 1, int(n * 0.9))], "max": vals[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    mb_items = json.load(open(os.path.join(a.data_dir, "sanitized-mbpp.json"), encoding="utf-8"))
    bf_items = [json.loads(l) for l in open(os.path.join(a.data_dir, "BFCL_v3_simple.json"), encoding="utf-8") if l.strip()]
    gt = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data_dir, "possible_answer_BFCL_v3_simple.json"), encoding="utf-8") if l.strip()}
    mb_by_id = {str(x["task_id"]): x for x in mb_items}
    bf_by_id = {x["id"]: x for x in bf_items}

    mb = merge([os.path.join(a.dir, "mbpp_v11.jsonl")] +
               sorted(glob.glob(os.path.join(a.dir, "mbpp_v11_s*.jsonl"))))
    bf = merge([os.path.join(a.dir, "bfcl_v11.jsonl")] +
               sorted(glob.glob(os.path.join(a.dir, "bfcl_v11_s*.jsonl"))))

    summary = {"mbpp": {}, "bfcl": {}}

    # ---------------- MBPP ----------------
    m_recs = [mb[k] for k in mb if k in mb_by_id]
    n_ok = sum(1 for r in m_recs if r.get("passed") or r.get("ok"))
    err = collections.Counter((r.get("error_type") or "unknown") for r in m_recs)
    syntax_ok = sum(1 for r in m_recs if r.get("error_type") not in ("syntax_error", "empty_code"))
    diag = collections.Counter()
    fails_detail = []
    for r in m_recs:
        it = mb_by_id[r["key"]]
        tn = tested_call_names(it["test_list"])
        dn = defined_names(r.get("code", ""))
        has_def = bool(dn)
        name_hit = bool(dn) and bool(tn & dn)
        diag["has_def"] += has_def
        diag["tested_name_defined"] += name_hit
        if not r.get("passed"):
            diag["fail_count"] += 1
            if has_def and not name_hit:
                diag["fail_but_wrong_def_name"] += 1
            elif has_def and name_hit:
                diag["fail_with_right_name"] += 1
            elif not has_def:
                diag["fail_no_def"] += 1
            fails_detail.append((r["key"], r.get("error_type"), sorted(tn), sorted(dn or set())))
    mb_sum = {
        "n_total": len(mb_items), "n_done": len(m_recs), "n_ok": n_ok,
        "rate": n_ok / max(1, len(m_recs)),
        "error_types": dict(err.most_common()),
        "hit_eos": sum(1 for r in m_recs if r.get("hit_eos")),
        "n_tok": stats([r.get("n_tok", 0) for r in m_recs]),
        "gen_sec_sum": round(sum(r.get("gen_sec", 0) for r in m_recs), 1),
        "exec_sec_sum": round(sum(r.get("exec_sec", 0) for r in m_recs), 1),
        "syntax_ok": syntax_ok,
        "diag": dict(diag),
        "failed_keys": [r["key"] for r in m_recs if not (r.get("passed") or r.get("ok"))],
    }
    summary["mbpp"] = mb_sum

    # ---------------- BFCL ----------------
    b_recs = [bf[k] for k in bf if k in bf_by_id]
    b_ok = sum(1 for r in b_recs if r.get("ok"))
    b_strict = sum(1 for r in b_recs if r.get("strict_exact"))
    b_parse = sum(1 for r in b_recs if r.get("parse_ok"))
    b_name = sum(1 for r in b_recs if r.get("func_name_match"))
    berr = collections.Counter((r.get("error_type") or "unknown") for r in b_recs if not r.get("ok"))
    pnotes = collections.Counter(r.get("parse_note", "") for r in b_recs)
    dotted = [r for r in b_recs if "." in r.get("func_name", "")]
    plain = [r for r in b_recs if "." not in r.get("func_name", "")]
    fail_short = []
    for r in b_recs:
        if not r.get("ok"):
            fail_short.append({"id": r["key"], "func": r.get("func_name"), "error_type": r.get("error_type"),
                               "error": (r.get("error") or "")[:300],
                               "raw": (r.get("raw") or "")[:400],
                               "strict_exact": r.get("strict_exact"),
                               "func_name_match": r.get("func_name_match")})
    bf_sum = {
        "n_total": len(bf_items), "n_done": len(b_recs), "n_ok": b_ok,
        "rate": b_ok / max(1, len(b_recs)),
        "strict_exact": b_strict, "parse_ok": b_parse, "func_name_match": b_name,
        "error_types": dict(berr.most_common()),
        "parse_notes": dict(pnotes.most_common()),
        "hit_eos": sum(1 for r in b_recs if r.get("hit_eos")),
        "n_tok": stats([r.get("n_tok", 0) for r in b_recs]),
        "gen_sec_sum": round(sum(r.get("gen_sec", 0) for r in b_recs), 1),
        "dotted": {"n": len(dotted), "ok": sum(1 for r in dotted if r.get("ok"))},
        "plain": {"n": len(plain), "ok": sum(1 for r in plain if r.get("ok"))},
        "failed": fail_short,
        "failed_keys": [r["key"] for r in b_recs if not r.get("ok")],
    }
    summary["bfcl"] = bf_sum
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    json.dump(summary, open(a.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("failed", "failed_keys")}
                      for k, v in summary.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
