# -*- coding: utf-8 -*-
"""**二值严判**（2026-11-23c）：取消 0.5 分，只有 0 / 1。

为什么重判：0.5 这道口子让"对一半"也算分，我方 18 个臂连续分比二值分高 10–16 题，
等于系统性抬高自己。改成 0/1 之后，三个口径（子智能体逐题、我的批量、我之前的连续分）
里只剩一个，可对外。

SYS 里明确：只答对一半 = 0。
输入：/root/autodl-tmp/{eval,eval_hf,api_runs}
输出：per-item /root/autodl-tmp/eval/BIN/<name>.jsonl；汇总 bin_judge.json
"""
from __future__ import annotations

import json, os, pathlib, sys, urllib.request

KEY = os.environ["DEEPSEEK_API_KEY"]
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 10
E = pathlib.Path("/root/autodl-tmp/eval")
BIN = E / "BIN"
BIN.mkdir(exist_ok=True)
SUMMARY = E / "bin_judge.json"
SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it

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


def load(d: pathlib.Path, name: str, tag: str):
    rows = []
    if tag == "api":
        p = d / ("%s_610_raw.jsonl" % name)
        if not p.is_file():
            return rows
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    else:
        for suite in ("v3", "tool", "supp"):
            p = d / ("%s_610_%s.jsonl" % (name, suite))
            if not p.is_file():
                continue
            for l in p.read_text(encoding="utf-8-sig").splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                r["suite"] = suite
                rows.append(r)
    for r in rows:
        r.setdefault("suite", "v3")
        it = bench.get((str(r.get("suite")), int(r.get("qid") or 0))) or {}
        r["_ref"] = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:200]
    return rows


TARGETS = []
for d, tag in ((pathlib.Path("/root/autodl-tmp/api_runs"), "api"),
               (pathlib.Path("/root/autodl-tmp/eval"), "eval"),
               (pathlib.Path("/root/autodl-tmp/eval_hf"), "hf")):
    if not d.is_dir():
        continue
    names = sorted({p.name.split("_610")[0] for p in d.glob("*_610_*.jsonl")})
    for n in names:
        TARGETS.append((d, n, tag))

summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.is_file() else {}
only = set(sys.argv[1:])
for d, name, tag in TARGETS:
    if only and name not in only:
        continue
    if name in summary:
        continue
    rows = load(d, name, tag)
    if not rows:
        continue
    out, fails = [], 0
    for k in range(0, len(rows), BATCH):
        b = rows[k:k + BATCH]
        try:
            v = judge(b)
        except Exception as e:
            fails += 1
            print("  批失败", name, k, str(e)[:50], flush=True)
            continue
        for i, r in enumerate(b, 1):
            out.append({"qid": r.get("qid"), "suite": str(r.get("suite")), "dim": r.get("dim"),
                        "q": str(r.get("q"))[:120], "a": str(r.get("text") or "")[:320],
                        "v": v.get(i, -1.0)})
    ok = sum(x["v"] for x in out if x["v"] >= 0)
    (BIN / ("%s.jsonl" % name)).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    summary[name] = {"n": len(out), "ok": ok, "rate": round(ok / max(1, len(out)) * 100, 1),
                     "fails": fails, "tag": tag}
    print(f"{name:26s} {ok:5.0f}/{len(out)} = {ok/max(1,len(out)):.1%}  fails={fails}", flush=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE", len(summary))
