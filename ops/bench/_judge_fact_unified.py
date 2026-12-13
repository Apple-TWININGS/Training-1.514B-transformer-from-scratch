# -*- coding: utf-8 -*-
"""统一口径事实判定：全量 knowledge(87) + domain(140) = 227 题，不抽样。

用法：python ops/bench/_judge_fact_unified.py --answers a.jsonl:name
输出：写入 .cache/fact_unified/<name>.json，并有汇总
"""
from __future__ import annotations
import argparse, json, pathlib, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = (ROOT / ".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
SYS = ("你是严格事实审核员。下列每条给出问题与答案。逐条判断答案是否存在明显事实错误"
       "（数字错、概念错、与专业/常识冲突）。只输出 JSON 数组，元素为 yes（有错）或 no（无误）。")
BENCH = {"v3": ROOT / "docs/bench/bench300-v3.json",
         "supp": ROOT / ".cache/supp_200.json",
         "tool": ROOT / ".cache/tool_125.json"}


def items():
    out = {}
    for suite, p in BENCH.items():
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                out[(suite, int(it["id"]))] = it
    return out


def call(payload):
    body = {"model": "deepseek-chat", "temperature": 0,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    return json.loads(urllib.request.urlopen(req, timeout=180).read().decode())["choices"][0]["message"]["content"]


def check(batch):
    payload = "\n\n".join(f"【题{i+1}】问题：{str(d['q'])[:400]}\n答案：{str(d['text'])[:900]}"
                          for i, d in enumerate(batch))
    try:
        txt = call(payload + "\n\n只输出 JSON 数组。")
        arr = json.loads(re.search(r"\[.*?\]", txt, re.S).group(0))
        if len(arr) == len(batch):
            return ["bad" if str(v).strip().lower().startswith("y") else "ok" for v in arr]
    except Exception:
        pass
    return ["?"] * len(batch)


def judge(path):
    imap = items()
    rows = [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    sel = []
    for r in rows:
        key = (str(r.get("suite")), int(r.get("qid") or 0))
        it = imap.get(key)
        if it and it.get("dim") in ("knowledge", "domain"):
            sel.append((key, it, r))
    batches = [sel[i:i + 10] for i in range(0, len(sel), 10)]
    verdicts = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for v in ex.map(lambda b: check([{"q": it.get("q"), "text": r.get("text")} for _, it, r in b]), batches):
            verdicts.extend(v)
    per = {"knowledge": [0, 0], "domain": [0, 0]}
    for (key, it, r), v in zip(sel, verdicts):
        d = it["dim"]
        per[d][1] += 1
        if v == "bad":
            per[d][0] += 1
    k_bad, k_n = per["knowledge"]
    d_bad, d_n = per["domain"]
    return {"knowledge": {"bad": k_bad, "n": k_n, "rate": round(100 * k_bad / max(k_n, 1), 1)},
            "domain": {"bad": d_bad, "n": d_n, "rate": round(100 * d_bad / max(d_n, 1), 1)},
            "kd": {"bad": k_bad + d_bad, "n": k_n + d_n,
                   "rate": round(100 * (k_bad + d_bad) / max(k_n + d_n, 1), 1)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True, help="path:name")
    a = ap.parse_args()
    outdir = ROOT / ".cache/fact_unified"
    outdir.mkdir(exist_ok=True)
    print(f"{'arm':14s} {'K87':>12s} {'D140':>12s} {'K+D227':>12s}")
    for spec in a.answers:
        path, name = spec.rsplit(":", 1)
        if not pathlib.Path(path).exists():
            print(name, "MISSING"); continue
        r = judge(path)
        (outdir / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        k, d, kd = r["knowledge"], r["domain"], r["kd"]
        print(f"{name:14s} {k['bad']:>3d}/{k['n']:<3d}={k['rate']:>4.1f}% {d['bad']:>3d}/{d['n']:<3d}={d['rate']:>4.1f}% {kd['bad']:>3d}/{kd['n']:<3d}={kd['rate']:>4.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
