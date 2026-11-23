# -*- coding: utf-8 -*-
"""全量 610 用 GPT 判：V9 的答案 vs regex（61 次调用，约 ¥2）"""
import json
import os
import pathlib
import urllib.request

KEY = os.environ["RUNAPI_KEY"]
BASE = "https://runapi.ai/v1/chat/completions"
MODEL = "gpt-6-astra"
BATCH = 10
OUT = pathlib.Path("/root/autodl-tmp/eval/gpt_judge_v815.json")

SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if not pathlib.Path(p).is_file():
        continue
    for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
        bench[(s, int(it["id"]))] = it

rows = []
for s in SUITES:
    f = pathlib.Path(f"/root/autodl-tmp/eval/v815_610_{s}.jsonl")
    if not f.is_file():
        continue
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            r["suite"] = s
            rows.append(r)
print("题目", len(rows), flush=True)

SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。"
       "只判事实与要求是否满足，不看长短文采。"
       "v=1 完全正确；v=0.5 部分正确；v=0 错、答非所问、**或含有编造的错误事实**。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = []
    for i, r in enumerate(batch, 1):
        it = bench.get((r["suite"], int(r.get("qid") or 0))) or {}
        ref = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:160]
        items.append({"id": i, "q": str(r.get("q"))[:120], "ref": ref[:160],
                      "a": str(r.get("text") or "")[:320]})
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 500}).encode()
    req = urllib.request.Request(BASE, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    txt = d["choices"][0]["message"]["content"]
    s = txt[txt.find("{"): txt.rfind("}") + 1]
    return {int(x["id"]): float(x["v"]) for x in json.loads(s)["results"]}


gpt = regex = 0.0
agree = 0
diffs = []
bad = 0
for k in range(0, len(rows), BATCH):
    batch = rows[k:k + BATCH]
    try:
        vals = judge(batch)
    except Exception as exc:
        bad += 1
        print("批失败", k, str(exc)[:60], flush=True)
        continue
    for i, r in enumerate(batch, 1):
        g = vals.get(i, 0.0)
        rg = 1.0 if r.get("ok") else 0.0
        gpt += g
        regex += rg
        if (g >= 0.5) == bool(r.get("ok")):
            agree += 1
        elif len(diffs) < 30:
            diffs.append({"q": str(r.get("q"))[:60], "a": str(r.get("text"))[:120],
                          "regex": bool(r.get("ok")), "gpt": g})
    if (k // BATCH) % 10 == 0:
        print(f"  {k+len(batch)}/{len(rows)}  regex={regex:.0f} gpt={gpt:.1f}", flush=True)

n = len(rows)
res = {"n": n, "regex": regex, "gpt": gpt, "agree": agree, "failed_batches": bad,
       "diffs": diffs}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n最终：{n} 题 · regex {regex:.0f} ({regex/n:.1%}) · GPT {gpt:.1f} ({gpt/n:.1%}) · "
      f"一致率 {agree/n:.1%} · 失败批 {bad}")
print("→", OUT)
