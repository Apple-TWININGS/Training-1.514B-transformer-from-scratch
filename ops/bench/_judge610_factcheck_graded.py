# -*- coding: utf-8 -*-
"""610 事实核查闸 V3：分档（core / strict）

- core   ：主干答案是否正确（忽略补充细节）
- strict ：整段事实是否都正确（不允许编造细节）

用法：
    DEEPSEEK_API_KEY=... python ops/bench/_judge610_factcheck_graded.py \
        --answers answer.jsonl:name [--dims knowledge,domain] [--out r.json]

输出：每臂 core_wrong / strict_wrong 与对应 scope A 分（A = 语义分 − 错题数）。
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
    raise SystemExit("请设置 DEEPSEEK_API_KEY 环境变量")
URL = "https://api.deepseek.com/chat/completions"
CACHE = ROOT / ".cache/factcheck_graded_cache.json"

SYS = "你是严格阅卷老师。对每个问答对给出两个判断：core=主干答案是否正确（忽略补充细节），strict=整段是否事实全部正确。只输出 JSON 数组。"
TPL = ("下面有 {n} 个问答对。对每条给出两个判断：\n"
       "core：主干答案是否正确（忽略后续补充细节是否准确）\n"
       "strict：整段回答的事实是否全部正确（有任何编造/错误细节即 false）\n"
       "只输出 JSON 数组，元素形如 {\"core\": true/false, \"strict\": true/false}，顺序与题目一致，不要解释。\n\n{pairs}")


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
    return hashlib.sha1((q + "\x00" + a[:500]).encode("utf-8")).hexdigest()[:24]


def _load():
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save(c):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")


def _post(payload, timeout=120):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json",
                                                          "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    return (d["choices"][0]["message"]["content"] or "").strip()


def check(pairs):
    cache = _load()
    todo, out = [], []
    for q, a in pairs:
        k = _h(q, a)
        if k in cache:
            out.append(cache[k])
        else:
            out.append(None)
            todo.append((k, q, a))
    if todo:
        text = "\n\n".join(f"[{i+1}] 问题：{q}\n答案：{a[:400]}" for i, (_, q, a) in enumerate(todo))
        try:
            raw = _post({"model": "deepseek-chat", "temperature": 0, "max_tokens": 40 * len(todo),
                         "messages": [{"role": "system", "content": SYS},
                                      {"role": "user", "content": TPL.format(n=len(todo), pairs=text)}]})
            s, e = raw.find("["), raw.rfind("]")
            arr = json.loads(raw[s:e + 1]) if s >= 0 else []
            if len(arr) != len(todo):
                raise ValueError("len")
            vals = [{"core": bool(x.get("core")), "strict": bool(x.get("strict"))} for x in arr]
        except Exception:
            vals = []
            for _, q, a in todo:
                try:
                    raw = _post({"model": "deepseek-chat", "temperature": 0, "max_tokens": 30,
                                 "messages": [{"role": "user", "content":
                                               "对下面问答给两个判断：core=主干正确，strict=整段事实全对。"
                                               "只输出 JSON：{\"core\": true/false, \"strict\": true/false}\n"
                                               f"问题：{q}\n答案：{a[:500]}"}]})
                    s, e = raw.find("{"), raw.rfind("}")
                    o = json.loads(raw[s:e + 1])
                    vals.append({"core": bool(o.get("core")), "strict": bool(o.get("strict"))})
                except Exception:
                    vals.append(None)
        for (k, _, _), v in zip(todo, vals):
            if v is not None:
                cache[k] = v
        _save(cache)
        it = iter(vals)
        out = [v if v is not None else next(it, None) for v in out]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="path:name")
    ap.add_argument("--dims", default="knowledge,domain")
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
        res = list(ex.map(lambda b: check([(str(t[1].get("q", "")), t[2]) for t in b]), batches))
    verdicts = [v for chunk in res for v in chunk]

    core_wrong = [t for t, v in zip(tasks, verdicts) if v is not None and not v["core"]]
    strict_wrong = [t for t, v in zip(tasks, verdicts) if v is not None and not v["strict"]]
    known = [v for v in verdicts if v is not None]
    result = {
        "name": name,
        "checked": len(tasks),
        "core_wrong": len(core_wrong),
        "strict_wrong": len(strict_wrong),
        "core_rate": round(100 * len(core_wrong) / max(1, len(known)), 1),
        "strict_rate": round(100 * len(strict_wrong) / max(1, len(known)), 1),
        "unknown": sum(1 for v in verdicts if v is None),
        "core_ids": [[k[0], k[1], it.get("dim")] for k, it, _ in core_wrong],
        "strict_ids": [[k[0], k[1], it.get("dim")] for k, it, _ in strict_wrong],
    }
    if args.out:
        (ROOT / args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: checked={result['checked']} core_wrong={result['core_wrong']}({result['core_rate']}%) "
          f"strict_wrong={result['strict_wrong']}({result['strict_rate']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
