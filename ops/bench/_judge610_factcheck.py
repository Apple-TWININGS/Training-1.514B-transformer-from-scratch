# -*- coding: utf-8 -*-
"""610 事实核查闸 V2（BATCH，2026-12-10）

V1 是逐题调用（1 题 1 次 API），太贵。V2 改成**一次请求核查 10 题**：

    语义分（raw）     = 规则通过 + 语义捞回
    事实校正分（fact） = 语义分 − 事实错误的题

用法：
    DEEPSEEK_API_KEY=... python ops/bench/_judge610_factcheck.py \
        --answers answer.jsonl:name [--dims knowledge,domain,...] [--out r.json] [--batch 10]

实现要点：
- 每批最多 10 题，输出 JSON 数组（每题 yes/no），解析失败自动降级为逐题重试
- 结果按 (问题+答案) 哈希缓存到 .cache/factcheck_cache.json，重复跑不花钱
- 全 610 题（12 维）单臂约 61 次请求；10 臂约 600 次，成本 < $1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))

import _bench_judge_impl as jimpl  # noqa: E402

KEY = os.environ.get("DEEPSEEK_API_KEY")
if not KEY:
    raise SystemExit("请设置 DEEPSEEK_API_KEY 环境变量后再运行（不要把 key 写进仓库）")
URL = "https://api.deepseek.com/chat/completions"
CACHE = ROOT / ".cache/factcheck_cache.json"

SYS = "你是严格的阅卷老师：判断每个答案是否**正确回答**了对应问题（事实正确、逻辑成立）。只输出 JSON 数组。"
TPL = ("下面有 {n} 个问答对，请逐条判断答案是否正确回答了问题（事实正确、逻辑成立）。\n"
       "只输出 JSON 数组，元素为 \"yes\" 或 \"no\"，顺序与题目一致，不要任何解释。\n\n{pairs}")


def load_items():
    items = {}
    for f, key in (("docs/bench/bench300-v3-1123.json", "v3"),
                   ("dist/20261122/bench/tool_125.json", "tool"),
                   ("dist/20261122/bench/supp_200.json", "supp")):
        d = json.loads((ROOT / f).read_text(encoding="utf-8"))
        its = d.get("items") if isinstance(d, dict) else d
        for it in its:
            items[(key, int(it.get("id", it.get("qid"))))] = it
    return items


def _h(*parts: str) -> str:
    return hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()[:24]


def _load_cache() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def _post(payload: dict, timeout: int = 90) -> str:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json",
                                                          "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    return (d["choices"][0]["message"]["content"] or "").strip()


def check_batch(pairs: list[tuple[str, str]]) -> list[bool | None]:
    cache = _load_cache()
    out: list[bool | None] = []
    todo = []
    for q, a in pairs:
        k = _h(q, a[:500])
        if k in cache:
            out.append(cache[k])
        else:
            out.append(None)
            todo.append((k, q, a))
    if todo:
        text = "\n\n".join(f"[{i+1}] 问题：{q}\n答案：{a[:400]}" for i, (_, q, a) in enumerate(todo))
        prompt = TPL.format(n=len(todo), pairs=text)
        try:
            raw = _post({"model": "deepseek-chat", "temperature": 0, "max_tokens": 16 * len(todo),
                         "messages": [{"role": "system", "content": SYS},
                                      {"role": "user", "content": prompt}]})
            start, end = raw.find("["), raw.rfind("]")
            arr = json.loads(raw[start:end + 1]) if start >= 0 else []
            arr = [str(x).strip().lower().startswith("y") for x in arr]
            if len(arr) != len(todo):
                raise ValueError("length mismatch")
        except Exception:
            arr = []
            for _, q, a in todo:  # 降级：逐题
                try:
                    raw = _post({"model": "deepseek-chat", "temperature": 0, "max_tokens": 4,
                                 "messages": [{"role": "user", "content":
                                               f"判断答案是否正确回答（事实正确、逻辑成立），只输出 yes 或 no。\n问题：{q}\n答案：{a[:500]}"}]})
                    arr.append(raw.lower().startswith("y"))
                except Exception:
                    arr.append(None)
        for (k, _, _), v in zip(todo, arr):
            if v is not None:
                cache[k] = v
        _save_cache(cache)
        # 回填
        it = iter(arr)
        out = [v if v is not None else next(it, None) for v in out]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="path:name")
    ap.add_argument("--dims", default="all")
    ap.add_argument("--out", default="")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    path, name = args.answers.rsplit(":", 1)
    dims = None if args.dims in ("all", "*") else {d.strip() for d in args.dims.split(",") if d.strip()}
    rows = [json.loads(l) for l in open(ROOT / path, encoding="utf-8")]
    ans = {(r.get("suite"), int(r["qid"])): (r.get("text") or "") for r in rows}
    items = load_items()

    tasks = []
    for k, it in items.items():
        if k not in ans:
            continue
        if dims and it.get("dim") not in dims:
            continue
        try:
            ok = bool(jimpl.judge_item(it, ans[k]).get("ok"))
        except Exception:
            ok = False
        if ok:
            tasks.append((k, it, ans[k]))

    batches = [tasks[i:i + args.batch] for i in range(0, len(tasks), args.batch)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda b: check_batch([(str(t[1].get("q", "")), t[2]) for t in b]), batches))
    verdicts = [v for chunk in results for v in chunk]

    bad = [(k, it, a) for (k, it, a), v in zip(tasks, verdicts) if v is False]
    known = [v for v in verdicts if v is not None]
    result = {
        "name": name,
        "dims": "all" if dims is None else sorted(dims),
        "checked": len(tasks),
        "batches": len(batches),
        "fact_unknown": sum(1 for v in verdicts if v is None),
        "fact_wrong": len(bad),
        "fact_wrong_rate": round(100 * len(bad) / max(1, len(known)), 1),
        "wrong_ids": [[k[0], k[1], it.get("dim")] for k, it, _a in bad],
        "examples": [{"suite": k[0], "qid": k[1], "dim": it.get("dim"),
                      "q": str(it.get("q"))[:80], "a": a[:120]} for k, it, a in bad[:5]],
    }
    if args.out:
        (ROOT / args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: dims={result['dims']} checked={result['checked']} batches={len(batches)} "
          f"wrong={result['fact_wrong']} rate={result['fact_wrong_rate']}% unknown={result['fact_unknown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
