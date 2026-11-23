# -*- coding: utf-8 -*-
"""对**自训臂**的 610 答卷做 Flash 严判，逐题存档（qid/suite/dim/q/ref/a/ok/v）。

与 `_judge_ds_audit.py`（API 答卷版）同一 SYS/BATCH，区别只在数据源：
本脚本从 `/root/autodl-tmp/eval/<name>_610_{v3,tool,supp}.jsonl` 三份拼成 610 条。

用法：python -u ops/eval/_judge_ds_audit_local.py v815 v9 v814 ...
产出：/root/autodl-tmp/eval/AUDIT/<name>.jsonl
"""
import json, os, pathlib, sys, urllib.request

KEY = os.environ["DEEPSEEK_API_KEY"]
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 10
E = pathlib.Path("/root/autodl-tmp/eval")
OUT = E / "AUDIT_LOCAL"
OUT.mkdir(exist_ok=True)
SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it
#: 与 `_judge_ds_audit.py` 同一把尺子（内容判分；格式约束不进来，理由见那边的注释）
SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。只判事实与要求是否满足，不看长短文采。"
       "v=1 完全正确；v=0.5 部分正确；v=0 错、答非所问、或含编造事实。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = [{"id": i, "q": str(r.get("q"))[:120], "ref": str(r.get("_ref") or "")[:160],
              "a": str(r.get("text") or "")[:320]} for i, r in enumerate(batch, 1)]
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 500}).encode()
    req = urllib.request.Request(BASE, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode())
    t = d["choices"][0]["message"]["content"]
    return {int(x["id"]): float(x["v"]) for x in json.loads(t[t.find("{"): t.rfind("}") + 1])["results"]}


def load(name):
    rows = []
    for suite in ("v3", "tool", "supp"):
        p = E / ("%s_610_%s.jsonl" % (name, suite))
        if not p.is_file():
            continue
        for l in p.read_text(encoding="utf-8-sig").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            r["suite"] = suite
            it = bench.get((suite, int(r.get("qid") or 0))) or {}
            r["_ref"] = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:160]
            rows.append(r)
    return rows


for name in sys.argv[1:]:
    rows = load(name)
    if not rows:
        print("空", name, flush=True)
        continue
    out = []
    for k in range(0, len(rows), BATCH):
        b = rows[k:k + BATCH]
        try:
            v = judge(b)
        except Exception as e:
            print("  批失败", k, str(e)[:50], flush=True)
            v = {}
        for i, r in enumerate(b, 1):
            out.append({"qid": r.get("qid"), "suite": r.get("suite"), "dim": r.get("dim"),
                        "q": str(r.get("q"))[:120], "ref": str(r.get("_ref") or "")[:160],
                        "a": str(r.get("text") or "")[:320],
                        "ok": 1 if r.get("ok") in (True, "True", 1, "true") else 0,
                        "v": v.get(i, -1.0)})
    (OUT / ("%s.jsonl" % name)).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    ds = sum(x["v"] for x in out if x["v"] >= 0)
    rg = sum(x["ok"] for x in out)
    b1 = sum(1 for x in out if x["v"] == 1.0)
    half = sum(1 for x in out if x["v"] == 0.5)
    print(f"{name}: n={len(out)} regex={rg} ({rg/len(out):.1%}) "
          f"graded={ds:.1f} ({ds/len(out):.1%}) binary={b1} ({b1/len(out):.1%}) half={half}", flush=True)
print("DONE")
