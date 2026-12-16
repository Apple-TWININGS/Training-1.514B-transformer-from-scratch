# -*- coding: utf-8 -*-
"""SFT 语料修复（2026-12-16）

1) tool 题去泄漏：剥离「可用工具：...」公共前缀，按任务正文与 tool_125 比对
   （exact / contain / char 6-gram Jaccard≥0.5）→ 删除；
2) 短事实去错：对短事实 tag 的短答（15–300 字）逐条事实核查，判 no 删除，
   用 `.cache/sft_fact_cache.json` 缓存并定期落盘；
3) fact_fix 合并：与 fact_fix 同问题则用 fact_fix 答案覆盖，否则追加；
4) 输出修复后语料 + 报告。

用法：
  python ops/sft/_repair_sft.py --mix .cache/mix_v7_deleak.jsonl \
      --fact-fix docs/sft/fact_fix-20261215.jsonl \
      --out .cache/mix_v7_repaired.jsonl --report .cache/audit/sft_repair_20261216.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops/sft"))
from _audit_sft_facts import ask_batch, load_cache, save_cache  # noqa: E402

PUNCT = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()《》【】\[\]…\-—·]+")
FACT_TAGS_DEFAULT = "short_know,know,knowledge,k12,domain_oss,domain_policy,law_qa,biz"


def norm(t: str) -> str:
    return PUNCT.sub("", str(t or "")).lower()


def grams(t: str, n: int = 6) -> set:
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def q_of(p: str) -> str:
    t = str(p or "")
    if t.startswith("问："):
        t = t[2:]
    if "\n答：" in t:
        t = t.split("\n答：", 1)[0]
    return t.strip()


def tool_task(q: str):
    t = str(q or "")
    if not t.startswith("可用工具："):
        return None
    parts = t.split("\n")
    return parts[1].strip() if len(parts) >= 2 else None


def fkey(d: dict) -> str:
    import hashlib
    return hashlib.sha1((str(d["prompt"])[:400] + "\x00" + str(d["answer"])[:600]).encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--fact-fix", default=str(ROOT / "docs/sft/fact_fix-20261215.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--tool-bench", default=str(ROOT / "dist/20261122/bench/tool_125.json"))
    ap.add_argument("--tags", default=FACT_TAGS_DEFAULT)
    ap.add_argument("--min-len", type=int, default=15)
    ap.add_argument("--max-len", type=int, default=300)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-fact-check", action="store_true")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.mix, encoding="utf-8") if l.strip()]
    n0 = len(rows)
    # 1) tool task 去泄漏
    tool = json.loads(pathlib.Path(a.tool_bench).read_text(encoding="utf-8"))
    ev = [tool_task(it["q"]) for it in tool]
    ev = [x for x in ev if x]
    evn = [norm(x) for x in ev]
    evg = [grams(x) for x in evn]
    kept, tool_drop = [], 0
    for r in rows:
        task = tool_task(q_of(r.get("prompt", "")))
        if task is not None:
            t = norm(task)
            g = grams(t)
            if t in evn or any(len(e) >= 8 and e in t for e in evn):
                tool_drop += 1
                continue
            best = 0.0
            for eg in evg:
                if g and eg:
                    j = len(g & eg) / len(g | eg)
                    if j > best:
                        best = j
            if best >= 0.5:
                tool_drop += 1
                continue
        kept.append(r)
    print(f"rows {n0} -> tool_task_drop {tool_drop} -> {len(kept)}", flush=True)

    # 2) 短事实核查
    tags = {t.strip() for t in a.tags.split(",") if t.strip()}
    fact_idx = [i for i, r in enumerate(kept)
                if r.get("tag") in tags and a.min_len <= len(str(r.get("answer") or "")) <= a.max_len]
    cache = load_cache()
    todo = [i for i in fact_idx if fkey(kept[i]) not in cache]
    print(f"short-fact rows {len(fact_idx)}; cache hit {len(fact_idx)-len(todo)}; to check {len(todo)}", flush=True)
    verdict = {}
    if not a.no_fact_check and todo:
        batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
        t0 = time.time()
        done = 0

        def run(b):
            try:
                return ask_batch([(str(kept[i]["prompt"]), str(kept[i]["answer"])) for i in b])
            except Exception as ex:
                print("batch err", str(ex)[:80], flush=True)
                return ["unknown"] * len(b)

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for b, vs in zip(batches, ex.map(run, batches)):
                for i, v in zip(b, vs):
                    verdict[i] = v
                    if v != "unknown":
                        cache[fkey(kept[i])] = v
                done += 1
                if done % 100 == 0:
                    save_cache(cache)
                    print(f"  checked {done}/{len(batches)} batches · {time.time()-t0:.0f}s", flush=True)
        save_cache(cache)

    vmap = collections.Counter()
    drop_fact = 0
    filtered = []
    for i, r in enumerate(kept):
        if i in fact_idx:
            v = verdict.get(i) or cache.get(fkey(r), "unknown")
            vmap[v] += 1
            if v == "no":
                drop_fact += 1
                continue
        filtered.append(r)
    checked = sum(vmap.values())
    print(f"fact checked {checked}: {dict(vmap)}; dropped {drop_fact}", flush=True)

    # 3) fact_fix 覆盖/追加
    ff = [json.loads(l) for l in open(a.fact_fix, encoding="utf-8") if l.strip()]
    byq = {norm(q_of(r.get("prompt", ""))): j for j, r in enumerate(filtered)}
    replaced = added = 0
    for r in ff:
        k = norm(q_of(r.get("prompt", "")))
        if k in byq:
            filtered[byq[k]] = r
            replaced += 1
        else:
            byq[k] = len(filtered)
            filtered.append(r)
            added += 1
    print(f"fact_fix: replaced {replaced}, added {added} -> total {len(filtered)}", flush=True)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in filtered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {
        "mix": a.mix, "out": str(out), "rows_in": n0, "rows_out": len(filtered),
        "tool_task_drop": tool_drop,
        "short_fact_checked": checked, "fact_verdicts": dict(vmap),
        "fact_drop": drop_fact, "fact_drop_rate": round(drop_fact / max(checked, 1), 4),
        "fact_fix_replaced": replaced, "fact_fix_added": added,
        "tags": sorted(tags), "min_len": a.min_len, "max_len": a.max_len,
    }
    if a.report:
        rp = pathlib.Path(a.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
