# -*- coding: utf-8 -*-
"""从 research/bench_judge.py + ops/eval/_judge_reasoning.py 生成**独立** judge.py。

规则：
  1. 不 import 训练仓库的任何模块；只依赖标准库；
  2. `_load_code_tests()` 改读 `release/bench610/items/code_tests.json`；
  3. 删掉 `trained_qids()`（它读 docs/bench/mistake_registry.json，发布包不需要）；
  4. 追加 CLI：`--selftest` / `--audit`。

用法：python release/bench610/build/make_judge.py
每次改判据都重跑本脚本，保证 judge.py 不是手抄的。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
REPO = HERE.parents[3]

CLI = r'''

# ────────────────────────────────────────────────────────────────────────────
# CLI：--selftest / --audit
# ────────────────────────────────────────────────────────────────────────────
import argparse

DIMS = ("knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
        "fmt", "agent", "domain", "english", "translation", "longctx", "grammar")
LEGAL_CHECK = ("all", "not", "len_max", "len_min", "lines_min", "points_min",
               "json", "json_seq", "reqs", "regex")
_ROWS = ("id", "dim", "cls", "q", "want", "check", "max_tok")


def _load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise SystemExit(f"{path}:{ln}: JSON 解析失败：{exc}")
    return rows


def _default_items():
    here = pathlib.Path(__file__).resolve().parent
    out = [here / "items/610.jsonl"]
    tr = here / "items/trick20.jsonl"
    if tr.exists():
        out.append(tr)
    return [p for p in out if p.exists()]


def _default_gold():
    here = pathlib.Path(__file__).resolve().parent
    return here / "items/gold.jsonl"


def load_gold(path):
    g = {}
    for r in _load_jsonl(path):
        g[int(r["qid"])] = str(r.get("gold") or "")
    return g


def selftest(item_paths, gold_path, verbose=False):
    gold = load_gold(gold_path)
    items = []
    for p in item_paths:
        items.extend(_load_jsonl(p))
    miss = [it["id"] for it in items if int(it["id"]) not in gold]
    if miss:
        print(f"!! gold 缺 {len(miss)} 题：{miss[:15]}")
        return 1
    by = {}
    fails = []
    for it in items:
        d = it["dim"]
        cell = by.setdefault(d, [0, 0])
        cell[1] += 1
        v = judge_item(it, gold[int(it["id"])])
        if v["ok"]:
            cell[0] += 1
        else:
            fails.append((it["id"], d, v.get("why", "")))
    total_ok = sum(v[0] for v in by.values())
    total = sum(v[1] for v in by.values())
    for d in sorted(by):
        ok, n = by[d]
        print(f"  {d:12s} {ok:4d}/{n:<4d} {ok / n * 100:6.1f}%")
    print(f"  {'TOTAL':12s} {total_ok:4d}/{total:<4d} {total_ok / total * 100:6.1f}%")
    if fails:
        print(f"\n!! {len(fails)} 条 gold 没通过：")
        for qid, d, why in fails[:40]:
            print(f"  qid={qid} dim={d}: {why}")
        return 1
    print("\nOK: 全量 gold 100% 通过")
    return 0


def _pct(vals, q):
    if not vals:
        return 0
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def audit(item_paths):
    items = []
    for p in item_paths:
        items.extend(_load_jsonl(p))
    errs = []
    warn = []
    ids = {}
    for it in items:
        qid = it.get("id")
        if qid in ids:
            errs.append(f"重复 id {qid}（{ids[qid]} 与 {it.get('q','')[:20]}）")
        ids[qid] = it.get("q", "")[:20]
        missing = [k for k in _ROWS if k not in it]
        if missing:
            errs.append(f"id={qid}: 缺字段 {missing}")
        if it.get("dim") not in DIMS:
            errs.append(f"id={qid}: 非法 dim {it.get('dim')!r}")
        if not str(it.get("q") or "").strip():
            errs.append(f"id={qid}: 空题面")
        if not str(it.get("want") or "").strip():
            errs.append(f"id={qid}: 空 want")
        ck = it.get("check")
        if not isinstance(ck, dict) or not ck:
            errs.append(f"id={qid}: check 为空或不是 dict")
            continue
        bad = sorted(set(ck) - set(LEGAL_CHECK))
        if bad:
            errs.append(f"id={qid}: 非法 check 键 {bad}")
        for k in ("all",):
            if k in ck:
                if not isinstance(ck[k], list) or not all(isinstance(g, list) for g in ck[k]):
                    errs.append(f"id={qid}: {k} 结构非法")
                else:
                    for g in ck[k]:
                        if not g:
                            errs.append(f"id={qid}: {k} 有空组")
        for k in ("not",):
            if k in ck and (not isinstance(ck[k], list) or not ck[k]):
                errs.append(f"id={qid}: {k} 结构非法")
        if "json" in ck and not isinstance(ck["json"], dict):
            errs.append(f"id={qid}: json 不是 dict")
        if "json_seq" in ck and not isinstance(ck["json_seq"], list):
            errs.append(f"id={qid}: json_seq 不是 list")
        for k in ("len_min", "len_max", "lines_min", "points_min"):
            if k in ck and not isinstance(ck[k], int):
                errs.append(f"id={qid}: {k} 不是 int")
        if len(str(it.get("q") or "")) < 4:
            warn.append(f"id={qid}: 题面过短")
    # 统计
    cnt = {}
    for it in items:
        cnt[it["dim"]] = cnt.get(it["dim"], 0) + 1
    qlen = [len(str(it.get("q") or "")) for it in items]
    ck_cnt = {}
    for it in items:
        for k in (it.get("check") or {}):
            ck_cnt[k] = ck_cnt.get(k, 0) + 1
    print(f"items: {len(items)}  唯一 id: {len(set(ids))}")
    print("逐维计数：")
    for d in DIMS:
        if cnt.get(d):
            print(f"  {d:12s} {cnt[d]}")
    print("check 键分布：", dict(sorted(ck_cnt.items())))
    print("题面长度：min=%d p50=%.0f p90=%.0f max=%d"
          % (min(qlen), _pct(qlen, 0.5), _pct(qlen, 0.9), max(qlen)))
    print("长度桶：", {b: sum(1 for x in qlen if lo <= x < hi)
                       for b, lo, hi in (("<30", 0, 30), ("30-60", 30, 60),
                                         ("60-120", 60, 120), ("120-240", 120, 240),
                                         ("240+", 240, 10 ** 9))})
    gold_p = _default_gold()
    if gold_p.exists():
        cov = len({int(r["qid"]) for r in _load_jsonl(gold_p)} & {int(x["id"]) for x in items})
        print(f"gold 覆盖：{cov}/{len(items)}")
        if cov != len(items):
            errs.append(f"gold 覆盖不全：{cov}/{len(items)}")
    if warn:
        print("提醒：")
        for w in warn[:10]:
            print("  -", w)
    if errs:
        print(f"\n!! audit 发现 {len(errs)} 个问题：")
        for e in errs[:40]:
            print("  -", e)
        return 1
    print("\nOK: 无重复 id、无非法 check、无空题")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="610 题尺子 · 独立判分器（不含 torch / 不 import 训练代码）")
    ap.add_argument("--selftest", action="store_true", help="用 items/gold.jsonl 跑全量，必须 100%")
    ap.add_argument("--audit", action="store_true", help="检查重复 id / 非法 check / 空题 / 长度分布 / 逐维计数")
    ap.add_argument("--items", nargs="*", default=None, help="题库 jsonl（默认 items/610.jsonl + trick20.jsonl）")
    ap.add_argument("--gold", default=None, help="gold jsonl（默认 items/gold.jsonl）")
    args = ap.parse_args(argv)
    if not args.selftest and not args.audit:
        ap.print_help()
        return 0
    paths = [pathlib.Path(p) for p in (args.items or _default_items())]
    rc = 0
    if args.audit:
        print("== audit ==")
        rc |= audit(paths)
    if args.selftest:
        print("\n== selftest ==")
        rc |= selftest(paths, pathlib.Path(args.gold) if args.gold else _default_gold())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''


def main() -> int:
    src = (REPO / "research/bench_judge.py").read_text(encoding="utf-8")
    rs = (REPO / "ops/eval/_judge_reasoning.py").read_text(encoding="utf-8")

    # 1) 取出 reasoning 的实现（去掉 future / import re）
    m = re.search(r"^import re\s*$", rs, re.M)
    assert m, "没找到 import re"
    reasoning = rs[m.end():].strip("\n")

    # 2) 换掉 import 行，内联 reasoning
    old_import = "from ops.eval._judge_reasoning import judge_reasoning  # 2026-11-16"
    assert old_import in src, "没找到 reasoning import"
    src = src.replace(
        old_import,
        "# ── 推理专用判据（内联自 ops/eval/_judge_reasoning.py，2026-11-16）──\n"
        + reasoning,
    )

    # 3) code_tests 路径
    old_path = ('pathlib.Path(__file__).resolve().parents[1] / "docs/bench/code_tests.json"')
    assert old_path in src, "没找到 code_tests 路径"
    src = src.replace(old_path,
                      'pathlib.Path(__file__).resolve().parent / "items" / "code_tests.json"')

    # 4) 删掉 trained_qids（读仓库文件）
    cut = src.find("#: 训练过的题号登记表")
    if cut > 0:
        src = src[:cut].rstrip() + "\n"

    # 5) 换文件头
    head_end = src.find('"""', src.find('"""') + 3) + 3
    src = src[:head_end].replace(
        src[:head_end],
        '"""610 题尺子 · 独立判分器（判据 v5.6）。\n\n'
        '由 build/make_judge.py 自动生成，**不要手改**：\n'
        '  python release/bench610/build/make_judge.py\n\n'
        '不 import 训练仓库、不依赖 torch，只依赖标准库。\n'
        '  python judge.py --selftest   # 用 items/gold.jsonl 跑全量\n'
        '  python judge.py --audit      # 重复 id / 非法 check / 空题 / 长度分布 / 逐维计数\n'
        '"""',
    ) + src[head_end:]

    out = src.rstrip() + "\n" + CLI
    (PKG / "judge.py").write_text(out, encoding="utf-8", newline="\n")
    print("wrote", PKG / "judge.py", len(out), "chars")
    # 语法自检
    compile(out, str(PKG / "judge.py"), "exec")
    print("compile OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
