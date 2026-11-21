# -*- coding: utf-8 -*-
"""把 API 扩写结果（A）并回训练集（2026-11-21）

输入：verbose_tasks_A.jsonl（任务）+ API 产出 verbose_done_A.jsonl（{"id","answer"}）
输出：verbose_A.jsonl（prompt 加【详答】，tag=verbose）
过滤：答案 200–700 字、与 base_answer 高度相同（没扩写）的丢弃
"""
import json
import pathlib
import re

TASKS = pathlib.Path("/root/autodl-tmp/sft/verbose_tasks_A.jsonl")
DONE = pathlib.Path("/root/autodl-tmp/sft/verbose_done_A.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/verbose_A.jsonl")


def main() -> int:
    tasks = {r["id"]: r for r in (json.loads(l) for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip())}
    done = [json.loads(l) for l in DONE.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, drop = [], 0
    for d in done:
        t = tasks.get(d.get("id"))
        if not t:
            drop += 1
            continue
        ans = str(d.get("answer") or "").strip()
        base = str(t.get("base_answer") or "")
        if not (200 <= len(ans) <= 700):
            drop += 1
            continue
        if base and ans[:40] == base[:40] and len(ans) < len(base) * 1.5:
            drop += 1
            continue
        kept.append({"prompt": f"【详答】问：{t['q']}\n答：", "answer": ans,
                     "tag": "verbose", "src": "a_api"})
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept), encoding="utf-8")
    print(f"并入 {len(kept)} 条 · 丢弃 {drop} → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
