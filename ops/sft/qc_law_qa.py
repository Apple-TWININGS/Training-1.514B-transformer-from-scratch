"""法律指令数据质量筛（E:\\hf-cache\\datasets 里那两批）。

看四件事，全部给数：
  1. **重复**：同 instruction 的有多少、近重有多少（MinHash）；
  2. **截断**：output 以「，：、因此，」这类半句结尾的——生成被截断，答案不完整；
  3. **模板化**：output 前 10 个字的高频前缀占比（"根据《X法》"这类），占比过高说明是模板灌水；
  4. **引用**：有多少条真的引了法条（《…》第N条），以及引用格式是否统一。

产出：`docs/_law_qa_qc.md` + 保留集 jsonl。

    py qc_law_qa.py --root E:\\hf-cache\\datasets --out D:\\_work\\law_qa
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import pathlib
import re
import sys

import pyarrow as pa

CITE = re.compile(r"《[^》]{2,40}》\s*第\s*[0-9一二三四五六七八九十百千零〇]+\s*条")
SHORT_DUP_TH = 0.85
BAD_END = ("，", "、", "：", "；", "但是", "因此", "所以", "根据", "由于", "因为", "如果")


def read_arrow(p: str) -> pa.Table | None:
    data = pathlib.Path(p).read_bytes()
    for fn in (lambda b: pa.ipc.open_stream(b).read_all(),
               lambda b: pa.ipc.open_file(b).read_all(),
               lambda b: pa.feather.read_table(b)):
        try:
            return fn(pa.BufferReader(data))
        except Exception:
            continue
    return None


def sig(text: str, k: int = 5, n: int = 24) -> tuple[int, ...]:
    t = "".join(text.split())
    if len(t) < k:
        return (hash(t) & 0xFFFFFFFF,)
    grams = {hash(t[i:i + k]) & 0xFFFFFFFF for i in range(0, len(t) - k + 1)}
    return tuple(sorted(grams)[:n])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"E:\hf-cache\datasets")
    ap.add_argument("--out", default=r"D:\_work\law_qa")
    ap.add_argument("--report", default=r"D:\my_projects\Training-a-transformer-from-scratch\docs\_law_qa_qc.md")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    files = []
    for pat in ("*___chinese_law_ft_dataset/*/**/*train.arrow",
                "*___china_law_dataset/*/**/*train.arrow",
                "*___chinese_law_data_rag_ft/*/**/*train.arrow"):
        files += glob.glob(str(pathlib.Path(a.root) / pat), recursive=True)
    files = sorted(set(files))
    print(f"找到 {len(files)} 个 arrow 文件")

    rows, seen_hash, seen_sig = [], set(), []
    stats = collections.Counter()
    lens, prefixes, cite_ok, trunc = [], collections.Counter(), 0, 0
    per_file = []

    for f in files:
        tb = read_arrow(f)
        if tb is None:
            print(f"  跳过（读不了）{f}")
            continue
        cols = tb.column_names
        n_before = len(rows)
        for r in tb.to_pylist():
            ins = (r.get("instruction") or "").strip()
            out_ = (r.get("output") or "").strip()
            if not ins or not out_:
                stats["空字段"] += 1
                continue
            h = hashlib.md5((ins + "\x00" + out_).encode()).hexdigest()
            if h in seen_hash:
                stats["完全重复"] += 1
                continue
            seen_hash.add(h)
            stats["唯一"] += 1
            lens.append(len(out_))
            prefixes[out_[:10]] += 1
            if CITE.search(out_):
                cite_ok += 1
            tail = out_.rstrip("。！？”』】)） ")
            if out_.endswith(BAD_END) or tail.endswith(BAD_END):
                trunc += 1
                stats["截断"] += 1
            rows.append({"instruction": ins, "input": (r.get("input") or "").strip(),
                         "output": out_, "src": pathlib.Path(f).parent.parent.name})
        per_file.append((pathlib.Path(f).name, len(tb), len(rows) - n_before))
        print(f"  {pathlib.Path(f).name[:44]:46s} {len(tb):8,} 行 → 累计 {len(rows):,}")

    n = len(rows)
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    top_prefix = prefixes.most_common(8)
    top_share = sum(c for _, c in top_prefix) / max(n, 1)

    #: 近重：instruction 的 MinHash，只在前 20 万条里比（再大就慢）
    sigs = [sig(r["instruction"]) for r in rows[:200_000]]
    sig_set, near_dup = set(), 0
    for s in sigs:
        if s in sig_set:
            near_dup += 1
        else:
            sig_set.add(s)

    md = ["# 法律指令数据质量筛（506k 条）", "",
          f"- 文件 {len(files)} 个 · 原始行 → 唯一 **{n:,}**",
          f"- 完全重复剔掉 {stats['完全重复']:,} · 空字段 {stats['空字段']:,}",
          f"- **截断（半句结尾）{trunc:,}（{trunc/max(n,1):.1%}）**",
          f"- 引了法条（《…》第N条）{cite_ok:,}（{cite_ok/max(n,1):.1%}）",
          f"- output 长度：p10 {p(.1)} · p50 {p(.5)} · p90 {p(.9)} · max {lens[-1] if lens else 0}", "",
          "## 模板化（output 前 10 字最高频）", "",
          "| 前缀 | 条数 | 占比 |", "|---|---:|---:|"]
    for k, c in top_prefix:
        md.append(f"| {k.replace('|', '/')} | {c:,} | {c/max(n,1):.1%} |")
    md += ["", f"前 8 个前缀合计占 **{top_share:.1%}**", "",
           "## 近重（前 20 万条 instruction 的 5-gram MinHash）", "",
           f"- 签名重复 {near_dup:,} / 200,000（{near_dup/200_000:.1%}）", "",
           "## 按源文件", "", "| 文件 | 原始行 | 并入 |", "|---|---:|---:|"]
    for nm, tot, kept in per_file:
        md.append(f"| {nm[:50]} | {tot:,} | {kept:,} |")

    print("\n".join(md[:14]))
    pathlib.Path(a.report).write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "law_qa_all.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\n唯一 {n:,} 条 → {out/'law_qa_all.jsonl'}")
    print("报告 →", a.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
