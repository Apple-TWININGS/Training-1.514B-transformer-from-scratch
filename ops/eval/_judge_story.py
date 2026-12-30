#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Judge story/creative probe outputs on fluency and story quality.

This is a project-internal, single-judge rubric.  The same script, prompt and
model should be used for every arm compared; scores are not comparable to the
historical V7d 1.20/5 judge.

Inputs
  --short : <name>_v7probe.jsonl  (fields dim, q, a)
  --long  : longprobe_qa_<name>.jsonl (fields id, prompt, a, chars)
  --stories10 : <name>_10stories.jsonl (fields id, title, kind, type, prompt, story)
Outputs
  --out   : item-level scores JSON, plus a small summary on stdout.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import time
import urllib.request

import yaml

BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
SYS = (
    "你是一位严格的中文文学编辑，评估模型写故事/创意文本的质量。只评估给出的回答，不改写。"
    "请按 0-5 整数打分：\n"
    "- fluency：语言是否流畅自然、中文是否地道，是否有明显重复、断裂、病句、翻译腔或空话套话。"
    "0=不可读/严重退化；1=明显问题；2=及格但生硬；3=通顺；4=自然流畅；5=很自然、有节奏、有质感。\n"
    "- story：作为故事/创意文本是否成立：人物、场景、事件推进、结尾是否完整；是否有吸引力、想象力或情绪。"
    "若题目不是叙事（如文案/祝福），按对应文体的完成度与创意评估。0=不成立；1=明显失败；2=平庸；3=不错；4=很好；5=出色。\n"
    "- instruction：是否遵守题目的内容、字数、体裁、结尾等显式要求；有明显长度/体裁违规就扣分。\n"
    "- overall：综合质量，以“读起来是否是一篇好故事/好文字”为准，不要机械平均。\n"
    "评分要严格，2 分是及格但平庸；不要因为答案长或辞藻多就给高分。"
    "只输出 JSON：{\"fluency\":n,\"story\":n,\"instruction\":n,\"overall\":n,\"comment\":\"一句中文理由\"}。"
)


def load_key() -> str:
    k = os.environ.get("DEEPSEEK_API_KEY", "")
    if k:
        return k
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        v = (d.get("refs") or {}).get("DEEPSEEK_API_KEY")
        if isinstance(v, str) and v:
            return v
    raise SystemExit("DEEPSEEK_API_KEY not found (env or ~/.dsh/.credentials.yaml)")


KEY = load_key()


def call_one(item: dict) -> tuple[dict | None, str]:
    content = (
        f"题目：{item['prompt']}\n"
        f"要求类型：{item['kind']}\n"
        f"回答：\n{item['answer']}\n"
    )
    payload = json.dumps({
        "model": MODEL, "temperature": 0, "max_tokens": 300,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": content}],
    }).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(BASE, data=payload, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                x = json.loads(m.group(0))
                out = {k: int(x[k]) for k in ("fluency", "story", "instruction", "overall")}
                if all(0 <= out[k] <= 5 for k in out):
                    out["comment"] = str(x.get("comment", ""))[:240]
                    return out, ""
            return None, f"bad_json:{txt[:160]}"
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                return None, f"{type(e).__name__}:{e}"
            time.sleep(2 * (attempt + 1))
    return None, "unreachable"


def read_items(a) -> list[dict]:
    items = []
    if a.short:
        short = [json.loads(l) for l in open(a.short, encoding="utf-8") if l.strip()]
        dims = set(a.dims.split(",")) if a.dims else None
        for i, r in enumerate(short):
            if dims and str(r.get("dim")) not in dims:
                continue
            items.append({"id": f"short:{i}", "kind": f"short/{r.get('dim')}",
                          "prompt": str(r.get("q", "")),
                          "answer": str(r.get("a") or r.get("text") or "")})
    if a.long:
        long = [json.loads(l) for l in open(a.long, encoding="utf-8") if l.strip()]
        for r in long:
            items.append({"id": f"long:{r.get('id')}", "kind": "long story",
                          "prompt": str(r.get("prompt", "")), "answer": str(r.get("a", ""))})
    if a.stories10:
        stories = [json.loads(l) for l in open(a.stories10, encoding="utf-8") if l.strip()]
        for r in stories:
            items.append({"id": f"story:{r.get('id')}", "kind": "story",
                          "prompt": str(r.get("prompt", "")),
                          "answer": str(r.get("story", ""))})
    if a.max_chars > 0:
        for it in items:
            it["answer"] = it["answer"][:a.max_chars]
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--short", default="")
    ap.add_argument("--long", default="")
    ap.add_argument("--stories10", default="")
    ap.add_argument("--dims", default="creative,literary")
    ap.add_argument("--out", default=".cache/story_judge")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=6000)
    a = ap.parse_args()
    items = read_items(a)
    if not items:
        raise SystemExit("no items")
    outdir = pathlib.Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(call_one, it): it for it in items}
        for fut in concurrent.futures.as_completed(futs):
            it = futs[fut]
            score, err = fut.result()
            rec = {"id": it["id"], "kind": it["kind"], "prompt": it["prompt"][:500],
                   "answer": it["answer"][:600], "score": score, "error": err}
            results.append(rec)
            s = score or {}
            print(f"{a.name} {it['id']} flu={s.get('fluency')} story={s.get('story')} "
                  f"instr={s.get('instruction')} overall={s.get('overall')} err={err[:60]}",
                  flush=True)
    results.sort(key=lambda x: x["id"])
    ok = [r for r in results if r["score"]]
    def avg(k):
        return round(sum(r["score"][k] for r in ok) / max(1, len(ok)), 3)
    summary = {"name": a.name, "n": len(results), "n_ok": len(ok),
               "model": MODEL, "elapsed_sec": round(time.time() - t0, 1),
               "mean": {k: avg(k) for k in ("fluency", "story", "instruction", "overall")},
               "items": results}
    (outdir / f"{a.name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("name", "n", "n_ok", "mean", "elapsed_sec")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
