#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Semantic language-quality + factual-error judge for 610-v3en answers.

Two independent fields per answer:
  lang 1..5 : fluency / naturalness / coherence / format, NOT factual correctness
  fact 0|1|2: 1 = clear factual error or fabrication; 0 = no clear factual error;
              2 = not applicable / cannot verify (creative, format, tool call,
              pure math/logic calculation errors, etc.)

Fact errors are deliberately narrower than correctness: a wrong arithmetic
answer is not a factual error unless it states a false factual claim.  This
keeps "语感" and "事实错误" separate from the existing strict semantic score.

Usage:
  DEEPSEEK_API_KEY=... python ops/eval/_judge610_lang_fact.py \
      --answers path.jsonl --name arm --out-dir .cache/semantic_v3en/lang_fact \
      --bench-version v3en --resume
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import time
import urllib.request

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
SYS = (
    "你是严格的双维度评审员。对每条给出 q（问题）、ref（参考要点，仅用于事实判断）、a（回答）。\n"
    "1) lang：1-5 整数，只评语言表达质量（通顺、自然、连贯、语法、格式清晰），"
    "不因事实对错、是否答对或长度扣分。1=乱码/严重重复/不可读；2=明显生硬或语法错误多；"
    "3=基本可读但机械/不自然；4=自然流畅；5=非常自然、地道、凝练。\n"
    "2) fact：1=回答中存在明显知识性事实错误、编造或与公认事实/参考要点矛盾；"
    "0=没有明显事实错误；2=题目不涉及可核查的事实知识，或无法判断"
    "（纯创意写作、格式/翻译要求、工具调用、纯数学/逻辑计算错误等均标 2）。"
    "不要把算错、答非所问或格式不合规本身当作事实错误。\n"
    "只输出 JSON：{\"results\":[{\"id\":1,\"lang\":4,\"fact\":0},...]}，不要解释。"
)
SYS_SHA = hashlib.sha256(SYS.encode()).hexdigest()[:12]


def load_bench(root: pathlib.Path, version: str) -> dict:
    spec = importlib.util.spec_from_file_location("b610", root / "ops/eval/_board610_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.load_bench(root, version)


def call(items: list[dict]) -> tuple[dict, int]:
    payload = json.dumps({"model": MODEL, "temperature": 0,
                          "messages": [{"role": "system", "content": SYS},
                                       {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                          "max_tokens": 1800}).encode("utf-8")
    req = urllib.request.Request(BASE, data=payload, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=150) as r:
        d = json.loads(r.read().decode("utf-8"))
    txt = d["choices"][0]["message"]["content"]
    ntok = int(d.get("usage", {}).get("completion_tokens") or 0)
    m = re.search(r"\{.*\}", txt, re.S)
    out = {}
    if m:
        try:
            for x in (json.loads(m.group(0)).get("results") or []):
                if "id" in x and "lang" in x and "fact" in x:
                    lang = int(x["lang"]); fact = int(x["fact"])
                    if 1 <= lang <= 5 and fact in (0, 1, 2):
                        out[int(x["id"])] = {"lang": lang, "fact": fact}
        except Exception:
            pass
    return out, ntok


def call_one(item: dict) -> tuple[dict | None, int]:
    payload = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": 80,
                          "messages": [{"role": "system", "content": SYS},
                                       {"role": "user", "content": json.dumps([item], ensure_ascii=False)}]}).encode("utf-8")
    req = urllib.request.Request(BASE, data=payload, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.loads(r.read().decode("utf-8"))
        txt = d["choices"][0]["message"]["content"]
        ntok = int(d.get("usage", {}).get("completion_tokens") or 0)
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            for x in (json.loads(m.group(0)).get("results") or []):
                if "lang" in x and "fact" in x:
                    lang, fact = int(x["lang"]), int(x["fact"])
                    if 1 <= lang <= 5 and fact in (0, 1, 2):
                        return {"lang": lang, "fact": fact}, ntok
    except Exception:
        pass
    return None, 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default=".cache/semantic_v3en/lang_fact")
    ap.add_argument("--root", default=".")
    ap.add_argument("--bench-version", choices=["v3", "v3en"], default="v3en")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    root = pathlib.Path(a.root).resolve()
    bench = load_bench(root, a.bench_version)
    rows = [json.loads(l) for l in pathlib.Path(a.answers).read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = []
    for r in rows:
        key = (str(r.get("suite")), int(r["qid"]))
        it = bench.get(key)
        if not it:
            continue
        todo.append({"qid": int(r["qid"]), "suite": str(r.get("suite")),
                     "dim": str(r.get("dim") or it.get("dim") or ""),
                     "q": str(r.get("q") or it.get("q") or "")[:200],
                     "ref": str(it.get("want") or it.get("answer") or it.get("ref") or "")[:250],
                     "a": str(r.get("text") or "")[:600]})
    if a.limit:
        todo = todo[:a.limit]
    outd = pathlib.Path(a.out_dir); outd.mkdir(parents=True, exist_ok=True)
    res_path = outd / f"{a.name}.jsonl"
    done = set()
    if a.resume and res_path.exists():
        for l in res_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(int(json.loads(l)["qid"]))
            except Exception:
                pass
    pending = [x for x in todo if x["qid"] not in done]
    print(f"{a.name}: items {len(todo)} · done {len(done)} · pending {len(pending)} · batch {a.batch}", flush=True)

    def batches(xs, n):
        for i in range(0, len(xs), n):
            yield xs[i:i + n]

    def run_chunk(chunk):
        payload = [{"id": x["qid"], "q": x["q"], "ref": x["ref"], "a": x["a"]} for x in chunk]
        got, ntok = {}, 0
        for _ in range(3):
            try:
                got, ntok = call(payload)
                if len(got) >= max(1, len(payload) // 2):
                    break
            except Exception:
                time.sleep(1.5)
        for x in chunk:
            if x["qid"] in got:
                continue
            v, nt = call_one({"id": x["qid"], "q": x["q"], "ref": x["ref"], "a": x["a"]})
            ntok += nt
            if v is not None:
                got[x["qid"]] = v
        return got, ntok

    total_tok = 0
    chunks = list(batches(pending, a.batch))
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex, res_path.open("a", encoding="utf-8") as f:
        for chunk, (got, ntok) in zip(chunks, ex.map(run_chunk, chunks)):
            total_tok += ntok
            meta_by_qid = {x["qid"]: x for x in chunk}
            for qid, v in got.items():
                meta = meta_by_qid.get(qid)
                if meta is not None:
                    f.write(json.dumps({"qid": qid, "suite": meta["suite"], "dim": meta["dim"],
                                        "lang": v["lang"], "fact": v["fact"], "sys_sha": SYS_SHA},
                                       ensure_ascii=False) + "\n")
            f.flush()
    print(f"{a.name}: done; approx completion tokens {total_tok}; output {res_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
