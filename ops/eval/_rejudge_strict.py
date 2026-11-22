# -*- coding: utf-8 -*-
"""严格判据 + 全量复核表（2026-11-22）。

背景：v8.10 的 204 分里有"答对开头 + 后面胡说"也被判对的情况（人工抽检发现），
精确率约 71%。这里在**不改模型、不重跑生成**的前提下，对已存下的逐题答案重新判一遍：

新增三条严格规则（只在旧判据判「对」时追加，不会把已判错的翻成对）：
  ① **自问自答**：答案里又出现「问：」「答：」「Q:」「A:」——说明它把下一题也写进来了。
  ② **客观题超长**：「长江是哪条河」这种，答案 > 160 字基本是后面接胡话。
  ③ **12 字重复 ≥3 次**：比现有 24 字 ≥2 次更紧，抓"谢谢大家谢谢大家谢谢大家"。

产物：
  · 控制台：每个子卷 旧分 → 新分，按维度拆
  · /root/autodl-tmp/eval/review_<版本>_610.tsv：610 题全量复核表（可拉回本机人工过）

用法：
  python ops/eval/_rejudge_strict.py --version v810
  python ops/eval/_rejudge_strict.py --version v4        # 对比历史版本
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

REPO = pathlib.Path("/root/repo")
sys.path.insert(0, str(REPO))
from research.bench_judge import clean, judge_item  # noqa: E402

EVAL = pathlib.Path("/root/autodl-tmp/eval")
SUITES = ("v3", "tool", "supp", "trick")
QA_MARK = re.compile(r"[问Q][：:]\s*|^答[：:]|[\n。；;]\s*答[：:]")
SHORT_DIMS = {"knowledge", "fmt", "safety", "pii", "tool", "math", "arith"}


def strict_ok(item: dict, ans: str, old: dict) -> tuple[bool, str]:
    """旧判据判对时，再过三条严格规则。"""
    if not old.get("ok"):
        return False, old.get("why") or "旧判据判错"
    body = str(ans or "")
    flat = clean(body)
    # ① 自问自答
    if len(QA_MARK.findall(body)) >= 2:
        return False, "严格：自问自答（答案里又开了新问答）"
    # ② 客观题超长 —— 2026-11-22 删除：这条是我拍的，没有依据，
    #    实测 100–200 字的答案本来通过率就低（22–26%），再加这条等于二次惩罚。
    # ③ 短片段重复
    if len(flat) >= 36:
        for k in (16, 12):
            c = collections.Counter(flat[i:i + k] for i in range(len(flat) - k + 1))
            if c and c.most_common(1)[0][1] >= 3:
                return False, f"严格：{k} 字片段重复 ≥3 次"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="如 v810 / v4 / v89")
    a = ap.parse_args()

    rows_all: list[dict] = []
    tot_old = tot_new = 0
    by_dim_old: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_dim_new: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    flipped: list[dict] = []

    print(f"===== 复核 {a.version} 的 610 =====")
    for suite in SUITES:
        p = EVAL / f"{a.version}_610_{suite}.jsonl"
        if not p.is_file():
            print(f"  [{suite}] 缺文件 {p.name}")
            continue
        rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        o = n = 0
        for r in rows:
            ans = r.get("text") or ""
            old = {"ok": bool(r.get("ok")), "why": r.get("why") or ""}
            ok2, why2 = strict_ok(r, ans, old)
            o += old["ok"]
            n += ok2
            d = str(r.get("dim") or "?")
            by_dim_old[d][1] += 1
            by_dim_old[d][0] += old["ok"]
            by_dim_new[d][1] += 1
            by_dim_new[d][0] += ok2
            rec = {"suite": suite, "qid": r.get("qid"), "dim": d, "q": r.get("q"),
                   "ans": ans, "old_ok": old["ok"], "old_why": old["why"],
                   "new_ok": ok2, "new_why": why2}
            rows_all.append(rec)
            if old["ok"] and not ok2:
                flipped.append(rec)
        tot_old += o
        tot_new += n
        print(f"  [{suite}] 旧 {o}/{len(rows)} ({o/len(rows):.1%})  →  新 {n}/{len(rows)} ({n/len(rows):.1%})")

    print(f"\n  ★ 合计 旧 {tot_old}/{len(rows_all)} = {tot_old/max(1,len(rows_all)):.1%}"
          f"  →  新 {tot_new}/{len(rows_all)} = {tot_new/max(1,len(rows_all)):.1%}")

    print("\n  按维度：")
    print(f"    {'dim':12s} {'旧':>12s} {'新':>12s}")
    for d in sorted(by_dim_old, key=lambda x: -by_dim_old[x][1]):
        o, t = by_dim_old[d]
        n = by_dim_new[d][0]
        print(f"    {d:12s} {o:>4d}/{t:<4d} {o/t:5.1%}   {n:>4d}/{t:<4d} {n/t:5.1%}")

    print(f"\n  被严格规则翻成错的：{len(flipped)} 题")
    why_cnt = collections.Counter(r["new_why"] for r in flipped)
    for k, v in why_cnt.most_common():
        print(f"    ×{v}  {k}")

    out = EVAL / f"review_{a.version}_610.tsv"
    with out.open("w", encoding="utf-8") as f:
        f.write("suite\tqid\tdim\told_ok\tnew_ok\tnew_why\tq\tans\n")
        for r in rows_all:
            q = str(r["q"] or "").replace("\t", " ").replace("\n", " ")
            an = str(r["ans"] or "").replace("\t", " ").replace("\n", " ")[:400]
            f.write(f"{r['suite']}\t{r['qid']}\t{r['dim']}\t{int(r['old_ok'])}\t"
                    f"{int(r['new_ok'])}\t{r['new_why']}\t{q}\t{an}\n")
    print(f"\n  全量复核表 → {out}")


if __name__ == "__main__":
    main()
