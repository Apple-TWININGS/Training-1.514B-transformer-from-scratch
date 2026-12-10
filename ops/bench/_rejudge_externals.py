# -*- coding: utf-8 -*-
"""从归档 eval_hf 答卷重建外部模型 610 答卷并统一重判（规则 + 语义）。"""
import json, pathlib, sys
ROOT = pathlib.Path(".").resolve()
ARCH = ROOT/"docs/_archive-610-20261123/dist/api_runs/eval_hf"
MODELS = ["qwen35-0.8b-instruct","qwen25-0.5b-inst","minicpm4-0.5b","r1-distill-1.5b",
          "hunyuan-0.5b","llama-3.2-1b-instruct","gemma-3-270m-it","olmo-1b","qwen25-1.5b-inst"]
def build(stem):
    rows = []
    for suite in ("v3","tool","supp"):
        p = ARCH/f"{stem}_610_{suite}.jsonl"
        if not p.exists(): continue
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            rows.append({"suite": suite, "qid": d.get("qid"), "text": d.get("text") or ""})
    return rows
out_dir = pathlib.Path(".cache/ext_rejudge"); out_dir.mkdir(parents=True, exist_ok=True)
for stem in MODELS:
    rows = build(stem)
    if len(rows) < 600:
        print(stem, "skip, only", len(rows)); continue
    p = out_dir/f"{stem}_610.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(stem, len(rows), "->", p)
