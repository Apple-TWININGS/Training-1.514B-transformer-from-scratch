#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""610-v1 大模型语义重判（DeepSeek API，0/1 严判，2026-12-31）。

与 `_judge610_batch_v2.py` 的区别：
  - 题库 = **610-v1**（v3 285 去 agent + tool 125 + supp 200；不换 general140）；
  - 输出 0/1：v=1 完全正确；v=0 错/部分对/答非所问/编造；同时记录 raw v（万一模型回了 0.5）。

SYS 与 batch_v2 相同（0/1 严判，部分对算 0）。每批最多 25 题，断点续跑，可校准。

用法：
  DEEPSEEK_API_KEY=sk-... python ops/eval/_judge610_v1_llm.py \
      --answers a.jsonl b.jsonl ... --out-dir out/ --batch 25 --workers 4 --resume
  # key 也可放文件：--key-file .cache/.dsh_flash1214_key
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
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

SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。只判事实与要求是否满足，不看长短文采。"
       "只给两种分：v=1 完全正确（关键事实、结论、必要要素全对）；"
       "v=0 不正确（错、答非所问、含编造事实、或只答对一半/部分对）。"
       "没有 0.5，部分正确也算 0。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")
SYS_SHA = hashlib.sha256(SYS.encode()).hexdigest()[:12]

SUITES = {"v3": ("docs/bench/bench300-v3-1123.json", True),
          "tool": ("dist/20261122/bench/tool_125.json", False),
          "supp": ("dist/20261122/bench/supp_200.json", False)}


def load_bench(root: pathlib.Path) -> dict:
    out = {}
    for suite, (rel, skip) in SUITES.items():
        p = root / rel
        if not p.is_file():
            raise SystemExit(f"缺题目文件 {p}")
        items = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(items, dict):
            items = items.get("items") or items.get("questions") or []
        for it in items:
            if skip and it.get("dim") == "agent":
                continue
            out[(suite, int(it["id"]))] = it
    return out


def call(items: list[dict], key: str, base: str, model: str) -> tuple[dict, int]:
    body = json.dumps({"model": model, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 1200}).encode("utf-8")
    req = urllib.request.Request(base, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
    txt = d["choices"][0]["message"]["content"]
    ntok = int(d.get("usage", {}).get("completion_tokens") or 0)
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return {}, ntok
    try:
        res = json.loads(m.group(0)).get("results") or []
    except Exception:
        return {}, ntok
    out = {}
    for x in res:
        try:
            out[int(x["id"])] = float(x["v"])
        except Exception:
            pass
    return out, ntok


def run_chunk(chunk, key, base, model):
    payload = [{"id": x["qid"], "q": x["q"], "ref": x["ref"], "a": x["a"]} for x in chunk]
    got, ntok = {}, 0
    for _ in range(3):
        try:
            got, ntok = call(payload, key, base, model)
            if len(got) >= max(1, len(payload) // 2):
                break
        except Exception as e:
            print(f"  [retry] {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(1.5)
    missing = [x for x in chunk if x["qid"] not in got]
    for x in missing:
        try:
            one, nt = call([{"id": x["qid"], "q": x["q"], "ref": x["ref"], "a": x["a"]}], key, base, model)
            got.update(one); ntok += nt
        except Exception:
            pass
    return got, ntok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calibrate", type=int, default=0, help="先在前 N 题上判两遍，看一致性")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="冒烟：每条答卷只判前 N 题")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base", default="https://api.deepseek.com/chat/completions")
    ap.add_argument("--key-file", default="")
    ap.add_argument("--max-ans-chars", type=int, default=800)
    a = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key and a.key_file:
        key = pathlib.Path(a.key_file).read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit("缺 DEEPSEEK_API_KEY（或 --key-file）")

    root = pathlib.Path(a.root).resolve()
    bench = load_bench(root)
    outd = pathlib.Path(a.out_dir); outd.mkdir(parents=True, exist_ok=True)
    meta = {"sys_sha": SYS_SHA, "model_requested": a.model, "bench": "610-v1", "batch": a.batch}
    print(f"[llm610] bench={len(bench)} items · model={a.model} · batch={a.batch} · sys_sha={SYS_SHA}", flush=True)

    for idx, ans in enumerate(a.answers):
        ans = pathlib.Path(ans)
        name = ans.stem
        rows = [json.loads(l) for l in ans.open(encoding="utf-8") if l.strip()]
        todo = []
        for r in rows:
            key2 = (str(r.get("suite")), int(r["qid"]))
            it = bench.get(key2)
            if not it:
                continue
            todo.append({"qid": int(r["qid"]), "suite": str(r.get("suite")),
                         "dim": str(r.get("dim") or it.get("dim") or ""),
                         "q": str(r.get("q") or it.get("q") or "")[:200],
                         "ref": str(it.get("want") or "")[:400],
                         "a": str(r.get("text") or r.get("answer") or "")[:a.max_ans_chars]})
        if a.limit:
            todo = todo[:a.limit]
        res_path = outd / f"{name}.jsonl"
        done = {}
        if a.resume and res_path.exists():
            for l in res_path.open(encoding="utf-8"):
                try:
                    d = json.loads(l); done[int(d["qid"])] = d
                except Exception:
                    pass
        pending = [x for x in todo if x["qid"] not in done]
        print(f"== {name}: 题 {len(todo)} · 已完成 {len(done)} · 待判 {len(pending)}", flush=True)

        if a.calibrate and idx == 0 and not done:
            sample = todo[:a.calibrate]
            with cf.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(run_chunk, sample, key, a.base, a.model)
                fb = ex.submit(run_chunk, sample, key, a.base, a.model)
                ra, _ = fa.result(); rb, _ = fb.result()
            agree = sum(1 for k in ra if k in rb and ra[k] == rb[k]); n = max(1, len(ra))
            print(f"[calibrate] {n} 题两次一致 {agree}/{n} = {agree/n*100:.0f}%", flush=True)
            (outd / "_calibration.json").write_text(json.dumps(
                {"n": n, "agree": agree, "rate": agree / n, "a": ra, "b": rb}, ensure_ascii=False, indent=1), encoding="utf-8")
            if agree / n < 0.85:
                print("[calibrate] ⚠ 一致性 <85%，停止", flush=True)
                return 2

        def batches(xs, n):
            for i in range(0, len(xs), n):
                yield xs[i:i + n]

        t0 = time.time(); calls = 0; toks = 0; got_all = dict(done)
        with res_path.open("a", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for got, ntok in ex.map(lambda ch: run_chunk(ch, key, a.base, a.model), batches(pending, a.batch)):
                calls += 1; toks += ntok
                idx_by_qid = {x["qid"]: x for x in pending}
                for qid, v in got.items():
                    rec = idx_by_qid.get(qid)
                    if rec:
                        line = {"qid": qid, "suite": rec["suite"], "dim": rec["dim"], "v": v}
                        f.write(json.dumps(line, ensure_ascii=False) + "\n")
                        got_all[qid] = line
                f.flush()
                print(f"  {len(got_all)}/{len(todo)} · calls {calls} · {time.time()-t0:.0f}s", flush=True)

        # summarize
        import collections
        n = len(todo)
        binok = 0; part = 0; dims_b = collections.Counter(); dims_n = collections.Counter()
        for x in todo:
            v = got_all.get(x["qid"], {}).get("v", 0)
            dims_n[x["dim"]] += 1
            if v >= 1:
                binok += 1; dims_b[x["dim"]] += 1
            if v >= 0.5:
                part += 1
        summary = {"name": name, "n": n, "llm_bin": binok, "llm_bin_rate": round(100 * binok / max(1, n), 1),
                   "llm_partial": part, "dims": {d: [dims_b.get(d, 0), dims_n[d]] for d in dims_n},
                   "model_requested": a.model, "sys_sha": SYS_SHA, "calls": calls, "completion_tokens": toks,
                   "sec": round(time.time() - t0, 1)}
        (outd / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{name}] LLM 0/1 = {binok}/{n} ({summary['llm_bin_rate']}%) · partial>={part} · calls={calls} · {summary['sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
