#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Strict semantic judge for the 50 translation items of 610-v3en.

The board rule is keyword-only (short business phrases); this script asks a
judge whether each answer is a faithful, complete translation of the source,
allowing paraphrases.  It is a separate ruler, not a replacement for the board.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import pathlib
import re
import sys
import urllib.request

import yaml

BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
SYS = (
    "你是严格的翻译阅卷老师。每题给出：q（翻译指令和原文）、ref（一个可接受译文的要点）、a（考生译文）。"
    "判断考生译文是否忠实、完整、语义正确。允许同义表达、不同语序和常见专名译法；"
    "若数字、否定、主体、关键修饰或主要信息错误/遗漏/添加，判 0；必须全句正确才算 1，部分正确也是 0。"
    "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}，不要解释。"
)


def load_key():
    k = os.environ.get("DEEPSEEK_API_KEY", "")
    if k:
        return k
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    return d["refs"]["DEEPSEEK_API_KEY"]


KEY = load_key()


def load_bench(root, version="v3en"):
    spec = importlib.util.spec_from_file_location("bscore", root / "ops/eval/_board610_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.load_bench(root, version)


def call(items):
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 800}).encode("utf-8")
    req = urllib.request.Request(BASE, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    txt = d["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return {}
    try:
        return {int(x["id"]): int(x["v"]) for x in json.loads(m.group(0)).get("results") or []
                if "id" in x and "v" in x}
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default=".cache/translation_judge")
    ap.add_argument("--batch", type=int, default=25)
    a = ap.parse_args()
    root = pathlib.Path(a.root).resolve()
    bench = load_bench(root)
    rows = [json.loads(l) for l in pathlib.Path(a.answers).open(encoding="utf-8") if l.strip()]
    items = []
    for r in rows:
        if str(r.get("dim")) != "translation":
            continue
        it = bench.get((str(r.get("suite")), int(r["qid"])))
        if not it:
            continue
        items.append({"id": int(r["qid"]), "q": str(it.get("q", "")),
                      "ref": str(it.get("want", "")), "a": str(r.get("text") or r.get("answer") or "")[:500]})
    print(f"{a.name}: translation items {len(items)}", flush=True)
    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(call, items[i:i + a.batch]) for i in range(0, len(items), a.batch)]
        for f in concurrent.futures.as_completed(futs):
            out.update(f.result())
    outd = pathlib.Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    res = {"name": a.name, "n": len(items), "n_judged": len(out),
           "correct": sum(1 for v in out.values() if v == 1),
           "empty": sum(1 for x in items if not x["a"].strip()),
           "items": [{"id": x["id"], "q": x["q"], "ref": x["ref"], "a": x["a"],
                      "v": out.get(x["id"]), "empty": not x["a"].strip()} for x in items]}
    (outd / f"{a.name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("name", "n", "n_judged", "correct", "empty")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
