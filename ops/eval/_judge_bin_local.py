# -*- coding: utf-8 -*-
"""本地跑 0/1 严判（不再占用 021，也不跟训练抢机器）。

答卷来源：`dist/sheets/`（从 021 打包回来的 eval / eval_hf / api_runs）
判据：与 `ops/eval/_judge_bin.py` **完全同一套** SYS——只给 0/1，部分正确算 0。
产出：`dist/20261123/bin/<name>.jsonl`（逐题）+ `dist/20261123/bin_local.json`（汇总）
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import pathlib
import sys
import threading
import urllib.request

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 10
ROOT = pathlib.Path(__file__).resolve().parents[2]
SHEETS = ROOT / "dist/sheets"
OUTD = ROOT / "dist/20261123/bin"
OUTD.mkdir(parents=True, exist_ok=True)
SUMMARY = ROOT / "dist/20261123/bin_local.json"
LOCK = threading.Lock()

SUITES = {"v3": ROOT / "docs/bench/bench300-v3-1123.json",
          "tool": ROOT / "dist/20261122/bench/tool_125.json",
          "supp": ROOT / "dist/20261122/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if p.is_file():
        for it in json.loads(p.read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it
print("bench:", {k: sum(1 for (s, _) in bench if s == k) for k in SUITES}, flush=True)

SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。只判事实与要求是否满足，不看长短文采。"
       "只给两种分：v=1 完全正确（关键事实、结论、必要要素全对）；"
       "v=0 不正确（错、答非所问、含编造事实、或只答对一半/部分对）。"
       "没有 0.5，部分正确也算 0。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = [{"id": i, "q": str(r.get("q"))[:160], "ref": str(r.get("_ref") or "")[:200],
              "a": str(r.get("text") or "")[:400]} for i, r in enumerate(batch, 1)]
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 500}).encode()
    req = urllib.request.Request(BASE, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    t = d["choices"][0]["message"]["content"]
    return {int(x["id"]): (1.0 if float(x["v"]) >= 1.0 else 0.0)
            for x in json.loads(t[t.find("{"): t.rfind("}") + 1])["results"]}


def load(name: str) -> list[dict]:
    rows = []
    for d in ("eval", "eval_hf", "api_runs", "."):
        base = SHEETS / d if d != "." else SHEETS
        p = base / ("%s_610_raw.jsonl" % name)
        if p.is_file():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
            break
        got = []
        for suite in ("v3", "tool", "supp"):
            f = base / ("%s_610_%s.jsonl" % (name, suite))
            if f.is_file():
                for l in f.read_text(encoding="utf-8-sig").splitlines():
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    r["suite"] = suite
                    got.append(r)
        if got:
            rows = got
            break
    for r in rows:
        r.setdefault("suite", "v3")
        it = bench.get((str(r.get("suite")), int(r.get("qid") or 0))) or {}
        r["_ref"] = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:200]
    return rows


def names() -> list[str]:
    ns = set()
    for d in ("eval", "eval_hf", "api_runs", "."):
        base = SHEETS / d if d != "." else SHEETS
        if not base.is_dir():
            continue
        for p in base.glob("*_610_*.jsonl"):
            ns.add(p.name.split("_610")[0])
    return sorted(ns)


def run_one(name: str) -> None:
    rows = load(name)
    if not rows:
        print(f"[跳过] {name}：无答卷", flush=True)
        return
    out, fails = [], 0
    for k in range(0, len(rows), BATCH):
        b = rows[k:k + BATCH]
        v = {}
        for attempt in range(3):
            try:
                v = judge(b)
                break
            except Exception:
                continue
        if not v:
            fails += 1
        for i, r in enumerate(b, 1):
            out.append({"qid": r.get("qid"), "suite": str(r.get("suite")), "dim": r.get("dim"),
                        "q": str(r.get("q"))[:120], "a": str(r.get("text") or "")[:320],
                        "v": v.get(i, -1.0)})
    ok = sum(x["v"] for x in out if x["v"] >= 0)
    (OUTD / ("%s.jsonl" % name)).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    rec = {"n": len(out), "ok": ok, "rate": round(ok / max(1, len(out)) * 100, 1), "fails": fails}
    with LOCK:
        cur = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.is_file() else {}
        cur[name] = rec
        SUMMARY.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name:26s} {ok:5.0f}/{len(out)} = {ok/max(1,len(out)):.1%}  fails={fails}", flush=True)


def main() -> int:
    done = set(json.loads(SUMMARY.read_text(encoding="utf-8"))) if SUMMARY.is_file() else set()
    skip = set(sys.argv[1:])
    todo = [n for n in names() if n not in done and n not in skip]
    print(f"共 {len(names())} 个，已判 {len(done)}，本轮 {len(todo)} 个", flush=True)
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(run_one, todo))
    print("DONE", len(todo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
