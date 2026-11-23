# -*- coding: utf-8 -*-
"""40 题试点：用 gpt-6-astra 当裁判，与 regex 判据对比（batch 10/次）。"""
import json
import os
import pathlib
import urllib.request

KEY = os.environ["RUNAPI_KEY"]
BASE = "https://runapi.ai/v1/chat/completions"
MODEL = "gpt-6-astra"
N = 40
BATCH = 10

bench = {it["id"]: it for it in json.loads(
    pathlib.Path("/root/repo/docs/bench/bench300-v3-1123.json").read_text(encoding="utf-8"))}
rows = []
for line in pathlib.Path("/root/autodl-tmp/eval/v9_610_v3.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        rows.append(json.loads(line))
rows = [r for r in rows if int(r.get("qid") or 0) in bench][:N]
print("样本", len(rows))

SYS = ("你是严格的阅卷老师。给每题：问题、参考答案要点、考生答案。"
       "只判事实与要求是否满足，不看长短、不看文采。"
       "v=1 完全正确；v=0.5 部分正确（关键点缺一或表述含糊）；v=0 错/答非所问/编造。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = []
    for i, r in enumerate(batch, 1):
        it = bench[int(r["qid"])]
        want = str(it.get("want") or "")
        items.append({"id": i, "q": str(r.get("q"))[:120],
                      "ref": want[:160] or str((it.get("check") or {}).get("all"))[:160],
                      "a": str(r.get("text") or r.get("ans"))[:300]})
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 400}).encode()
    req = urllib.request.Request(BASE, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode())
    txt = d["choices"][0]["message"]["content"]
    s = txt[txt.find("{"): txt.rfind("}") + 1]
    return json.loads(s)["results"]


gpt_sum = regex_sum = 0
agree = 0
diffs = []
for k in range(0, len(rows), BATCH):
    batch = rows[k:k + BATCH]
    res = judge(batch)
    by_id = {int(x["id"]): float(x["v"]) for x in res}
    for i, r in enumerate(batch, 1):
        g = by_id.get(i, 0.0)
        rg = 1.0 if r.get("ok") else 0.0
        gpt_sum += g
        regex_sum += rg
        if (g >= 0.5) == bool(r.get("ok")):
            agree += 1
        else:
            diffs.append({"q": str(r.get("q"))[:60], "a": str(r.get("text") or r.get("ans"))[:90],
                          "regex_ok": bool(r.get("ok")), "gpt": g, "dim": r.get("dim")})

n = len(rows)
print(f"\n{n} 题：regex 得分 {regex_sum:.0f}/{n} = {regex_sum/n:.0%}")
print(f"      GPT 得分   {gpt_sum:.1f}/{n} = {gpt_sum/n:.0%}")
print(f"      一致率 {agree}/{n} = {agree/n:.0%}")
print("\n分歧样本：")
for d in diffs[:6]:
    print(f"  [regex={int(d['regex_ok'])} gpt={d['gpt']}] {d['q']}")
    print(f"      A: {d['a']}")
