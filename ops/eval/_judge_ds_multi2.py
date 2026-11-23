# -*- coding: utf-8 -*-
"""对多份答卷跑 GPT 严判（一个模型一份，顺序跑）。"""
import json
import os
import pathlib
import sys
import urllib.request

KEY = os.environ["DEEPSEEK_API_KEY"]
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 10
OUT = pathlib.Path("/root/autodl-tmp/eval/ds_judge_multi2.json")

SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it

TARGETS = [
    ("qwen3-1.7b", "/root/autodl-tmp/eval_hf/qwen3-1.7b_610_{s}.jsonl"),
    ("llama-3.2-1b-instruct", "/root/autodl-tmp/eval_hf/llama-3.2-1b-instruct_610_{s}.jsonl"),
    ("minicpm4-0.5b", "/root/autodl-tmp/eval_hf/minicpm4-0.5b_610_{s}.jsonl"),
    ("hunyuan-0.5b", "/root/autodl-tmp/eval_hf/hunyuan-0.5b_610_{s}.jsonl"),
    ("r1-distill-1.5b", "/root/autodl-tmp/eval_hf/r1-distill-1.5b_610_{s}.jsonl"),
    ("qwen25-0.5b-inst", "/root/autodl-tmp/eval_hf/qwen25-0.5b-inst_610_{s}.jsonl"),
]
SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。"
       "只判事实与要求是否满足，不看长短文采。"
       "v=1 完全正确；v=0.5 部分正确；v=0 错、答非所问、或含编造事实。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = []
    for i, r in enumerate(batch, 1):
        ref = str(r.get("_ref") or "")[:160]
        items.append({"id": i, "q": str(r.get("q"))[:120], "ref": ref,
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
    return {int(x["id"]): float(x["v"]) for x in json.loads(txt[txt.find("{"): txt.rfind("}") + 1])["results"]}


res = {}
for name, pat in TARGETS:
    rows = []
    for s in SUITES:
        f = pathlib.Path(pat.format(s=s))
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            it = bench.get((s, int(r.get("qid") or 0))) or {}
            r["_ref"] = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:160]
            rows.append(r)
    if not rows:
        print(name, "无答卷", flush=True)
        continue
    gpt = regex = 0.0
    for k in range(0, len(rows), BATCH):
        batch = rows[k:k + BATCH]
        try:
            vals = judge(batch)
        except Exception as exc:
            print("  批失败", k, str(exc)[:50], flush=True)
            continue
        for i, r in enumerate(batch, 1):
            gpt += vals.get(i, 0.0)
            regex += 1.0 if r.get("ok") else 0.0
    res[name] = {"n": len(rows), "regex": regex, "gpt": gpt}
    print(f"{name}: n={len(rows)} regex={regex:.0f} ({regex/len(rows):.1%}) "
          f"gpt={gpt:.1f} ({gpt/len(rows):.1%})", flush=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("→", OUT)
