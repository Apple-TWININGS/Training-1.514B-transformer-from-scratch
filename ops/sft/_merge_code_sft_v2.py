# -*- coding: utf-8 -*-
"""把「旧数据修正产物 + 各语言生成产物」合并成 `data/sft/code_sft_v2.jsonl`。

合并顺序：先按语言配额抽，再全局去重；缺额如实报告（不拿别的语言硬填，
除非显式 --fill-with-python）。

规则：
  1. 结构/散文规则不过的直接丢（执行验证由 `_verify_code_sft.py` 负责；
     通常先用它 --write-clean 产出干净池再跑本脚本）
  2. 去重：同题面（规范化后完全一致）、5-gram Jaccard >= 0.78、同名函数最多 2 条
  3. 配额：python / cpp / java / sql / shell = 70 / 10 / 10 / 5 / 5
  4. 固定种子打散（训练时不要按语言聚堆）

用法：
    python ops/sft/_merge_code_sft_v2.py --target 10200
    python ops/sft/_merge_code_sft_v2.py --target 10200 --cache .cache/code_sft_v2 \
        --out data/sft/code_sft_v2.jsonl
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

ROOT = L.ROOT
CACHE = ROOT / ".cache" / "code_sft_v2"

#: 语言优先级（输出里按这个顺序报告）。源文件改成**目录里所有 raw_*.jsonl**，
#: 按语言分组后再按来源优先级排（新生成的在前，legacy_fixed 最后）。
LANGS = ["python", "cpp", "java", "sql", "shell"]
SHARE = {"python": 0.70, "cpp": 0.10, "java": 0.10, "sql": 0.05, "shell": 0.05}
KEYS = ("q", "a", "tests", "lang", "src")
#: py_short / py_tiny 是"只给代码"的短答案族，没有散文，和本任务要求的格式不符，**不收**
EXCLUDE_SRC = ("py_short", "py_tiny")
SRC_RANK = {"python": ["raw_py_func", "raw_py_algo", "raw_py_data", "raw_py_bugfix",
                       "raw_py_expr", "raw_py_"], "cpp": ["raw_cpp"], "java": ["raw_java"],
           "sql": ["raw_sql", "raw_sql_tmpl"], "shell": ["raw_shell_tmpl", "raw_shell"]}


def norm(q: str) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def rule_check(rec: dict) -> str:
    for k in KEYS:
        if k not in rec:
            return "缺字段 " + k
    if not str(rec["q"]).strip():
        return "题面为空"
    if not isinstance(rec["tests"], list) or len(rec["tests"]) < 2:
        return "tests<2"
    if "```" not in str(rec["a"]):
        return "答案没代码块"
    a = str(rec["a"])
    idea = a.split("\n\n")[0].strip().strip("。")
    m = re.search(r"^边界[：:]\s*(.+)$", a, re.M)
    bd = m.group(1).strip() if m else ""
    if not bd:
        return "缺边界"
    errs = L.check_prose(idea, bd, str(rec["q"]).split("\n")[0][:200])
    if errs:
        return "散文:" + "/".join(errs)
    return ""


class Dedup:
    def __init__(self):
        self.seen_q: set[str] = set()
        self.index: dict[str, list[str]] = defaultdict(list)
        self.names: Counter = Counter()

    def accept(self, rec: dict) -> bool:
        q = str(rec["q"])
        k = norm(q)
        if k in self.seen_q:
            return False
        sh = list(L.shingles(q, 5))[:20]
        cands: set[str] = set()
        for s in sh:
            cands.update(self.index.get(s, [])[:120])
        for other in cands:
            if L.jaccard(q, other) >= 0.78:
                return False
        nm = re.search(r"`\s*(?:def\s+)?([A-Za-z_]\w*)\s*\(", q)
        if nm and self.names[nm.group(1)] >= 2:
            return False
        self.seen_q.add(k)
        for s in sh:
            self.index[s].append(q)
        if nm:
            self.names[nm.group(1)] += 1
        return True


def load(cache: Path) -> dict[str, list[dict]]:
    """读 cache 目录下所有 raw_*.jsonl + legacy_fixed.jsonl，按 lang 分池。"""
    files = sorted(cache.glob("raw_*.jsonl"))
    leg = cache / "legacy_fixed.jsonl"
    if leg.is_file():
        files.append(leg)

    def rank(p: Path) -> tuple:
        name = p.stem
        if name == "legacy_fixed":
            return (9, name)
        for lang, pats in SRC_RANK.items():
            for i, pat in enumerate(pats):
                if name.startswith(pat):
                    return (i, name)
        return (8, name)

    files.sort(key=rank)
    pools: dict[str, list[dict]] = {k: [] for k in LANGS}
    bad = Counter()
    for p in files:
        n = 0
        for line in p.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                bad["json"] += 1
                continue
            if any(x in str(rec.get("src", "")) for x in EXCLUDE_SRC):
                bad["short_family"] += 1
                continue
            why = rule_check(rec)
            if why:
                bad[why.split(":")[0]] += 1
                continue
            lang = rec.get("lang")
            if lang not in pools:
                bad["badlang"] += 1
                continue
            pools[lang].append(rec)
            n += 1
        print(f"  {p.name}: 收 {n}")
    if bad:
        print(f"  [全部] 丢弃 {dict(bad)}")
    return pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=10200)
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "code_sft_v2.jsonl"))
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--fill-with-python", action="store_true",
                    help="某语言不够时用 python 回填（默认不回填，缺额如实写出）")
    args = ap.parse_args()

    cache = Path(args.cache)
    print(f"载入 {cache}:")
    pools = load(cache)
    for lang in LANGS:
        print(f"  -> {lang} 可用 {len(pools[lang])} 条")

    dedup = Dedup()
    picked: dict[str, list[dict]] = {}
    for lang, share in SHARE.items():
        want = int(round(args.target * share))
        got = []
        for rec in pools[lang]:
            if len(got) >= want:
                break
            if dedup.accept(rec):
                got.append(rec)
        picked[lang] = got
        print(f"{lang}: 配额 {want}，实取 {len(got)}")

    total = sum(len(v) for v in picked.values())
    short = args.target - total
    if short > 0 and args.fill_with_python:
        for rec in pools["python"]:
            if len(picked["python"]) >= int(round(args.target * SHARE["python"])) + short:
                break
            if dedup.accept(rec):
                picked["python"].append(rec)
        total = sum(len(v) for v in picked.values())

    rows = [r for v in picked.values() for r in v]
    random.Random(args.seed).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: r[k] for k in KEYS}, ensure_ascii=False) + "\n")

    by_lang = Counter(r["lang"] for r in rows)
    by_src = Counter(r["src"] for r in rows)
    tests = [len(r["tests"]) for r in rows]
    print(f"\n写出 {len(rows)} 条 -> {out}")
    print("语言分布:", {k: f"{v} ({v / max(1, len(rows)) * 100:.1f}%)" for k, v in by_lang.items()})
    print("来源分布:", dict(by_src))
    if tests:
        print(f"测试条数: min={min(tests)} avg={sum(tests) / len(tests):.1f} max={max(tests)}")
    print("去重后函数名数:", len(dedup.names))
    if short > 0 and not args.fill_with_python:
        print(f"!! 未达目标 {args.target}，差 {short} 条（按语言配额严格执行）")


if __name__ == "__main__":
    main()
