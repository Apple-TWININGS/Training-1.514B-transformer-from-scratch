# -*- coding: utf-8 -*-
"""SFT 事实过滤：把事实型 tag 的错答案从数据里摘掉（训练前清洗）

用法：
    python ops/sft/_filter_sft_facts.py --sft /path/mix.jsonl \
        --out /path/mix.factclean.jsonl \
        --report <HOME>/_fact_filter_report.json \
        --tags knowledge,know,wikidata,k12,domain --max-rate 0.30

行为：
- 事实型 tag 的行逐批核查（10 条/批，DeepSeek）
- 判错的行丢弃；非事实型 tag（code/tool/长答/安全等）原样保留
- 输出清洗后文件 + 报告（检查数/错误数/保留率）
- 缓存复用 .cache/sft_fact_cache.json，重复跑不花钱
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _audit_sft_facts import ask_batch, load_cache, save_cache  # noqa: E402

FACT_TAGS = "knowledge,know,wikidata,k12,domain"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--tags", default=FACT_TAGS)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    tags = set(t.strip() for t in a.tags.split(",") if t.strip())
    cache = load_cache()
    rows, kept, dropped = [], 0, 0
    fact_rows = []
    for line in pathlib.Path(a.sft).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        rows.append(d)
        if d.get("tag") in tags and d.get("prompt") and d.get("answer"):
            fact_rows.append(d)

    print(f"总行 {len(rows)}，事实型 {len(fact_rows)}")

    # 先查缓存
    import hashlib
    def key(d):
        return hashlib.sha1((str(d["prompt"])[:400] + "\x00" + str(d["answer"])[:600]).encode()).hexdigest()

    todo = [d for d in fact_rows if key(d) not in cache]
    print(f"缓存命中 {len(fact_rows)-len(todo)}，需核查 {len(todo)}")
    batches = [(todo[i:i+a.batch]) for i in range(0, len(todo), a.batch)]

    from concurrent.futures import ThreadPoolExecutor
    def run(b):
        try:
            return ask_batch([(str(d["prompt"]), str(d["answer"])) for d in b])
        except Exception as ex:
            print("batch fail", str(ex)[:60])
            return ["unknown"] * len(b)

    verdicts = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(run, batches):
            verdicts.extend(res)

    vi = 0
    for d in todo:
        v = verdicts[vi] if vi < len(verdicts) else "unknown"
        vi += 1
        if v != "unknown":
            cache[key(d)] = v
    save_cache(cache)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for d in rows:
            if d.get("tag") in tags and d.get("prompt") and d.get("answer"):
                v = cache.get(key(d), "unknown")
                if v == "no":
                    dropped += 1
                    continue
                kept += 1
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    checked = kept + dropped
    rate = dropped / max(1, checked)
    report = {"sft": a.sft, "out": a.out, "rows": len(rows), "fact_checked": checked,
              "dropped": dropped, "kept_fact": kept, "drop_rate": round(rate, 4),
              "tags": sorted(tags)}
    print(f"事实型检查 {checked}，丢弃 {dropped}（{100*rate:.1f}%），输出 {out}")
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
