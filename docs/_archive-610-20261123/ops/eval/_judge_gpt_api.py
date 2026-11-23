# -*- coding: utf-8 -*-
"""用 **GPT-6-Astra（runapi）** 复判 9 个商业 API 模型的 610 答卷，逐题存档。

目的：`docs/bench/strict1123.json` 里的严判分是 DeepSeek-V4.1-Flash 判的，
而榜上 `deepseek-flash`（=裁判本人）和 `deepseek-v4-pro`（=同门）两行有同 lab 风险。
用另一个家族（GPT）把 API 这一半再判一遍，才能真正说明"谁强"。

成本：每模型 61 次调用 ≈ ¥2。
产出：/root/autodl-tmp/eval/gpt_api/<name>.jsonl（逐题）+ gpt_judge_api.json（汇总）
"""
import json, os, pathlib, sys, urllib.request

KEY = os.environ["RUNAPI_KEY"]
BASE = "https://runapi.ai/v1/chat/completions"
MODEL = "gpt-6-astra"
BATCH = 10
E = pathlib.Path("/root/autodl-tmp/eval")
A = pathlib.Path("/root/autodl-tmp/api_runs")
OUTD = E / "gpt_api"
OUTD.mkdir(exist_ok=True)
SUMMARY = E / "gpt_judge_api.json"
SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it
SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。"
       "只判事实与要求是否满足，不看长短文采。"
       "v=1 完全正确；v=0.5 部分正确；v=0 错、答非所问、**或含有编造的错误事实**。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = [{"id": i, "q": str(r.get("q"))[:120], "ref": str(r.get("_ref") or "")[:160],
              "a": str(r.get("text") or "")[:320]} for i, r in enumerate(batch, 1)]
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 600}).encode()
    req = urllib.request.Request(BASE, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    t = d["choices"][0]["message"]["content"]
    return {int(x["id"]): float(x["v"]) for x in json.loads(t[t.find("{"): t.rfind("}") + 1])["results"]}


summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.is_file() else {}
for f in sorted(A.glob("*_610_raw.jsonl")):
    name = f.name.replace("_610_raw.jsonl", "")
    if name in summary:
        print("跳过", name, flush=True)
        continue
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    for r in rows:
        it = bench.get((str(r.get("suite") or "v3"), int(r.get("qid") or 0))) or {}
        r["_ref"] = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:160]
    out, fails = [], 0
    for k in range(0, len(rows), BATCH):
        b = rows[k:k + BATCH]
        try:
            v = judge(b)
        except Exception as e:
            fails += 1
            print("  批失败", k, str(e)[:60], flush=True)
            continue
        for i, r in enumerate(b, 1):
            out.append({"qid": r.get("qid"), "suite": r.get("suite") or "v3", "dim": r.get("dim"),
                        "q": str(r.get("q"))[:120], "ref": str(r.get("_ref") or "")[:160],
                        "a": str(r.get("text") or "")[:320], "v": v.get(i, -1.0)})
    ds = sum(x["v"] for x in out if x["v"] >= 0)
    b1 = sum(1 for x in out if x["v"] == 1.0)
    (OUTD / ("%s.jsonl" % name)).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    summary[name] = {"n": len(out), "gpt": ds, "binary": b1, "fails": fails}
    print(f"{name}: n={len(out)} gpt={ds:.1f} ({ds/max(1,len(out)):.1%}) "
          f"bin={b1} fails={fails}", flush=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE")
