# -*- coding: utf-8 -*-
"""对 `eval_hf/` 里的外部模型 610 答卷做 Flash 严判（补齐剩余外部模型）。

与 `_judge_ds_multi2.py` 同一 SYS/BATCH，区别：可指定名字、增量写盘、算二值+连续。
用法：python -u ops/eval/_judge_ds_hf.py gemma-3-270m-it olmo-1b ...
产出：/root/autodl-tmp/eval/ds_judge_hf.json
"""
import json, os, pathlib, sys, urllib.request

KEY = os.environ["DEEPSEEK_API_KEY"]
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 10
H = pathlib.Path("/root/autodl-tmp/eval_hf")
OUT = pathlib.Path("/root/autodl-tmp/eval/ds_judge_hf.json")
SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it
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
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    t = d["choices"][0]["message"]["content"]
    return {int(x["id"]): float(x["v"]) for x in json.loads(t[t.find("{"): t.rfind("}") + 1])["results"]}


out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
for name in sys.argv[1:]:
    if name in out:
        print("跳过", name, flush=True)
        continue
    rows = []
    for suite in ("v3", "tool", "supp"):
        p = H / ("%s_610_%s.jsonl" % (name, suite))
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
    if not rows:
        print("空", name, flush=True)
        continue
    ds = rg = b1 = 0.0
    for k in range(0, len(rows), BATCH):
        b = rows[k:k + BATCH]
        try:
            v = judge(b)
        except Exception as e:
            print("  批失败", k, str(e)[:50], flush=True)
            continue
        for i, r in enumerate(b, 1):
            ds += v.get(i, 0.0)
            b1 += 1.0 if v.get(i, 0.0) == 1.0 else 0.0
            rg += 1.0 if r.get("ok") in (True, "True", 1, "true") else 0.0
    out[name] = {"n": len(rows), "regex": rg, "ds": ds, "binary": b1}
    print(f"{name}: n={len(rows)} regex={rg:.0f} ({rg/max(1,len(rows)):.1%}) "
          f"ds={ds:.1f} ({ds/max(1,len(rows)):.1%}) bin={b1:.0f} ({b1/max(1,len(rows)):.1%})", flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE")
