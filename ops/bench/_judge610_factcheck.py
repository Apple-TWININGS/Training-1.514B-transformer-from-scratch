# -*- coding: utf-8 -*-
"""610 事实核查闸（FACT-CHECK V1, 2026-12-10）

背景：规则 + 语义两把尺子都会**放过事实错误的答案**（语义判官只看“是否像正确回答”，
不看事实对错）。实测在 knowledge/domain 两维，判为正确的答案里有 17%–46% 是事实错误
（Qwen2.5-1.5B 17.3%、ctV3 39.0%、V3 46.0%）。本模块把“事实核查”作为第三道闸：

    语义分（raw） = 规则通过 + 语义捞回
    事实校正分   = 语义分 − 事实错误（判为对但事实错误）

用法：
    python ops/bench/_judge610_factcheck.py --answers answer.jsonl:name \
        [--dims knowledge,domain] [--out result.json]

依赖 DEEPSEEK_API_KEY 环境变量（默认用仓库内置测试 key，仅限本机）。
结果缓存到 .cache/factcheck_cache.json，按 (问题+答案) 哈希去重，重复跑不再花钱。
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

PROMPT = (
    "判断这个答案是否**正确回答**了问题（事实正确、逻辑成立）。"
    "只输出 yes 或 no，不要解释。\n\n问题：{q}\n答案：{a}"
)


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


def _h(q: str, a: str) -> str:
    return hashlib.sha1((q + "\x00" + a).encode("utf-8")).hexdigest()[:24]


def check(q: str, a: str) -> bool | None:
    cache = {}
    if CACHE.exists():
        try:
            cache = json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    k = _h(q, a)
    if k in cache:
        return cache[k]
    body = json.dumps({"model": "deepseek-chat", "temperature": 0, "max_tokens": 4,
                       "messages": [{"role": "user", "content": PROMPT.format(q=q, a=a[:500])}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json",
                                                          "Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        ok = (d["choices"][0]["message"]["content"] or "").strip().lower().startswith("y")
    except Exception:
        return None
    cache[k] = ok
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="path:name")
    ap.add_argument("--dims", default="knowledge,domain")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    path, name = args.answers.rsplit(":", 1)
    dims = {d.strip() for d in args.dims.split(",") if d.strip()}
    rows = [json.loads(l) for l in open(ROOT / path, encoding="utf-8")]
    ans = {(r.get("suite"), int(r["qid"])): (r.get("text") or "") for r in rows}
    items = load_items()

    tasks = []
    for k, it in items.items():
        if it.get("dim") not in dims or k not in ans:
            continue
        try:
            ok = bool(jimpl.judge_item(it, ans[k]).get("ok"))
        except Exception:
            ok = False
        if ok:
            tasks.append((k, it, ans[k]))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        verdicts = list(ex.map(lambda t: check(str(t[1].get("q", "")), t[2]), tasks))
    bad = [(k, it, a) for (k, it, a), v in zip(tasks, verdicts) if v is False]
    known = [v for v in verdicts if v is not None]
    result = {
        "name": name,
        "dims": sorted(dims),
        "checked": len(tasks),
        "fact_unknown": sum(1 for v in verdicts if v is None),
        "fact_wrong": len(bad),
        "fact_wrong_rate": round(100 * len(bad) / max(1, len(known)), 1),
        "examples": [{"suite": k[0], "qid": k[1], "q": str(it.get("q"))[:80], "a": a[:120]}
                     for k, it, a in bad[:5]],
    }
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        (ROOT / args.out).write_text(text, encoding="utf-8")
    # 控制台可能是 GBK：只打 ASCII 摘要，完整 JSON 已落盘
    print(f"{name}: dims={result['dims']} checked={result['checked']} "
          f"fact_wrong={result['fact_wrong']} rate={result['fact_wrong_rate']}% "
          f"unknown={result['fact_unknown']} out={args.out or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
