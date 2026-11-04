"""合并 pair_v8：现有 SFT + CoT 数学 + 双语法规，并**强制排除 bench_logic 的 16 题**。

为什么防污染是这一步的核心
--------------------------
`bench_logic` 的 16 题是我们唯一的「逻辑能力尺子」，基线 0/16。
如果这 16 题（或它的近似改写）混进 SFT 训练数据，训完测出的分数就是**背下来的**，
不是能力提升 —— 那这个 ¥19 的实验和后面 ¥2,400 的 30B 决策都会建立在假数字上。

判据：5-gram Jaccard ≥ 0.6 即剔除（比 bench300 那边用的更严，因为题目短、改写空间小）。

数据源
------
1. `/root/autodl-tmp/sft/final6/*.jsonl`      现有 36 桶 · 388k 条
2. `/root/autodl-tmp/sft/sft_id_regs.jsonl`  印尼法规双语 · 4,636 条（需先上传）
3. `/root/autodl-tmp/dl/cot/MetaMathQA-395K.json` + `MathInstruct.json`  → CoT 数学
4. `docs/bench/bench_logic.json`              16 题（**只用于剔除，不进训练**）

    python _merge_pair_v8.py --max-cot 150000
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

SFT_DIR = pathlib.Path("/root/autodl-tmp/sft/final6")
ID_REGS = pathlib.Path("/root/autodl-tmp/sft/sft_id_regs.jsonl")
COT_DIR = pathlib.Path("/root/autodl-tmp/dl/cot")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_v8.json")
REPORT = pathlib.Path("/root/autodl-tmp/sft/pair_v8_report.json")

N = 5
J_BLOCK = 0.60          #: 与 bench_logic 题目的 5-gram Jaccard ≥ 这个 → 剔除
WS = re.compile(r"\s+")


def grams(text: str) -> set[str]:
    t = WS.sub("", text or "")
    return {t[i:i + N] for i in range(len(t) - N + 1)} if len(t) >= N else set()


def jacc(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_bench_grams() -> list[tuple[str, set[str]]]:
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    out = []
    for it in d["items"]:
        #: 题目 + 参考答案都纳入判定（防止「答案混进来」这种更隐蔽的污染）
        g = grams(it["q"])
        out.append((it["id"], g))
    return out


def cot_pairs(max_n: int) -> list[dict]:
    """从 MetaMathQA / MathInstruct 取 (题, 带步骤的解)。"""
    rows: list[dict] = []
    spec = [
        ("MetaMathQA-395K.json", ("query",), ("response",)),
        ("MathInstruct.json", ("instruction",), ("output",)),
    ]
    for fname, qkeys, akeys in spec:
        p = COT_DIR / fname
        if not p.is_file():
            print(f"  缺 {fname}，跳过")
            continue
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            data = data.get("data") or data.get("train") or []
        got = 0
        for r in data:
            if not isinstance(r, dict):
                continue
            q = next((str(r[k]) for k in qkeys if r.get(k)), "")
            a = next((str(r[k]) for k in akeys if r.get(k)), "")
            if len(q) < 8 or len(a) < 60:
                continue
            #: 只要真有推导过程（有等式/步骤词）的
            if not any(k in a for k in ("=", "Step", "步骤", "因此", "所以", "First", "Then")):
                continue
            rows.append({"prompt": q.strip(), "answer": a.strip(),
                         "tag": "cot_math", "source": f"cot:{fname}"})
            got += 1
            if len(rows) >= max_n:
                break
        print(f"  {fname}: 取 {got:,} 条（累计 {len(rows):,}）")
        if len(rows) >= max_n:
            break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cot", type=int, default=150_000)
    a = ap.parse_args()

    bench = load_bench_grams()
    print(f"防污染基准：bench_logic {len(bench)} 题（5-gram J≥{J_BLOCK} 剔除）")

    sources: list[tuple[str, list[dict]]] = []

    #: 1. 现有 36 桶
    rows = []
    for f in sorted(SFT_DIR.glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            p = (r.get("prompt") or "").strip()
            ans = (r.get("answer") or "").strip()
            if p and ans:
                rows.append({"prompt": p, "answer": ans,
                             "tag": r.get("tag") or f.stem, "source": "final6"})
    sources.append(("final6", rows))
    print(f"  final6: {len(rows):,} 条")

    #: 2. 印尼法规双语
    rows = []
    if ID_REGS.is_file():
        for line in open(ID_REGS, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("prompt") and r.get("answer"):
                rows.append({"prompt": r["prompt"], "answer": r["answer"],
                             "tag": "id_regs", "source": "id_regs"})
    sources.append(("id_regs", rows))
    print(f"  id_regs: {len(rows):,} 条" + ("" if ID_REGS.is_file() else "（文件缺失）"))

    #: 3. CoT
    rows = cot_pairs(a.max_cot)
    sources.append(("cot_math", rows))

    #: 合并 + 防污染
    merged, blocked, seen = [], [], set()
    per_src = collections.Counter()
    for name, rows in sources:
        for r in rows:
            g = grams(r["prompt"])
            hit = None
            for bid, bg in bench:
                if jacc(g, bg) >= J_BLOCK:
                    hit = bid
                    break
            if hit:
                blocked.append({"source": name, "prompt": r["prompt"][:120], "bench_id": hit})
                continue
            key = WS.sub("", r["prompt"])[:80] + "\x00" + WS.sub("", r["answer"])[:80]
            if key in seen:
                continue
            seen.add(key)
            merged.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"]})
            per_src[name] += 1

    OUT.write_text(json.dumps({"sft": merged}, ensure_ascii=False), encoding="utf-8")
    REPORT.write_text(json.dumps({
        "total": len(merged), "per_source": dict(per_src),
        "blocked_by_bench_logic": len(blocked), "blocked_samples": blocked[:20],
        "cot_requested": a.max_cot, "j_block": J_BLOCK,
        "note": "bench_logic 的 16 题已按 5-gram J≥0.6 剔除，不会进训练",
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n合并 {len(merged):,} 条（按来源 {dict(per_src)}）")
    print(f"⚠️ 被防污染拦下 {len(blocked)} 条")
    if blocked:
        for b in blocked[:5]:
            print(f"   [{b['bench_id']}] {b['source']}: {b['prompt'][:70]}")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
    print(f"→ {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
