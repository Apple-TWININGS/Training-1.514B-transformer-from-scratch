# -*- coding: utf-8 -*-
"""50 条分层抽检：执行 + 散文规则 + 人工可读清单。

抽样按 (lang, src) 分层，固定种子可复现；输出：
  1) 终端汇总：执行通过/失败、散文规则问题、测试条数分布
  2) `.cache/code_sft_v2/spotcheck50.md`：每条一行清单（题面摘要 / 思路 / 边界 / 测试数 / 执行结论），给人看

用法：
    python ops/sft/_spotcheck50.py --data data/sft/code_sft_v2.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402
import _verify_code_sft as V  # noqa: E402


def strat_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["lang"], r["src"])].append(r)
    keys = sorted(buckets)
    rnd = random.Random(seed)
    out: list[dict] = []
    #: 轮流从各层抽，直到抽满
    idx = {k: 0 for k in keys}
    for k in keys:
        rnd.shuffle(buckets[k])
    while len(out) < min(n, len(rows)):
        progressed = False
        for k in keys:
            if len(out) >= n:
                break
            if idx[k] < len(buckets[k]):
                out.append(buckets[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(L.ROOT / "data" / "sft" / "code_sft_v2.jsonl"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--md", default=str(L.ROOT / ".cache" / "code_sft_v2" / "spotcheck50.md"))
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in Path(args.data).open(encoding="utf-8") if ln.strip()]
    sample = strat_sample(rows, args.n, args.seed)
    res = [V.check_item(r, True) for r in sample]
    ok = sum(1 for r in res if r["ok"])
    exec_c = Counter(r["exec"] for r in res)
    prose_bad = Counter()
    for r in res:
        for e in r["prose"]:
            prose_bad[e.split(":")[0][:20]] += 1
    lens = [len(r["tests"]) for r in sample]
    print(f"抽 {len(sample)} 条：执行 {dict(exec_c)}，通过 {ok}")
    print(f"测试条数: min={min(lens)} avg={sum(lens)/len(lens):.1f} max={max(lens)}")
    print(f"散文问题: {dict(prose_bad) or '无'}")

    lines = ["# 代码 SFT v2 · 50 条抽检明细", "",
             f"- 数据：`{args.data}`", f"- 抽样：按 (lang, src) 分层，seed={args.seed}, n={args.n}",
             f"- 执行：{dict(exec_c)}，通过 {ok}/{len(sample)}",
             f"- 测试条数：min={min(lens)} / avg={sum(lens)/len(lens):.1f} / max={max(lens)}",
             f"- 散文规则问题：{dict(prose_bad) or '无'}", "",
             "| # | lang | src | 题面摘要 | 思路(<=40) | 边界(<=30) | tests | 执行 | 散文规则 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, (rec, r) in enumerate(zip(sample, res), 1):
        a = rec["a"]
        idea = a.split("\n\n")[0].replace("|", "｜")[:44]
        m = re.search(r"^边界[：:]\s*(.+)$", a, re.M)
        bd = (m.group(1) if m else "").replace("|", "｜")[:34]
        q = rec["q"].split("\n")[0].replace("|", "｜")[:52]
        lines.append(f"| {i} | {rec['lang']} | {rec['src']} | {q} | {idea} | {bd} | "
                     f"{len(rec['tests'])} | {r['exec']} | {'/'.join(r['prose']) or 'OK'} |")
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"明细写到 {args.md}")
    import json as _json
    rep = {
        "n": len(sample), "exec_ok": sum(1 for r in res if r["exec"] == "pass"),
        "exec": dict(exec_c), "ok_prose": sum(1 for r in res if not r["prose"]),
        "bad_prose": sum(1 for r in res if r["prose"]),
        "cover_ok": sum(1 for r in sample if len(r["tests"]) >= 4),
        "tests_avg": round(sum(lens) / len(lens), 1),
        "block": "\\n".join(lines[5:]),
    }
    (L.ROOT / ".cache" / "code_sft_v2" / "spotcheck.json").write_text(
        _json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
