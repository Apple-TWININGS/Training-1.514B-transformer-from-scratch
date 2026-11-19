# -*- coding: utf-8 -*-
"""英文 150 题评测（2026-11-20）

用法：
  python ops/eval/_eval_en.py --ckpt /root/autodl-tmp/ckpt1p5/sft_v7.pt --out /root/autodl-tmp/eval/en150_v7.json
  # 外部 HF 模型走 ops/eval/_eval610_hf.py 的 --bench 参数（见 README）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

from tokenizers import Tokenizer

EV = "/root/repo/ops/eval/_eval610.py"
spec = importlib.util.spec_from_file_location("ev610", EV)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

BENCH_EN = "/root/repo/docs/bench/bench_en_150.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default=BENCH_EN)
    a = ap.parse_args()

    items = json.loads(open(a.bench, encoding="utf-8").read())
    tok = Tokenizer.from_file(ev.TOK)
    model = ev.build(a.ckpt)
    print(f"模型 {os.path.basename(a.ckpt)} · 英文卷 {len(items)} 题", flush=True)

    import collections
    ok_by = collections.Counter()
    n_by = collections.Counter()
    recs = []
    t0 = time.time()
    for i, it in enumerate(items, 1):
        q = it["q"]
        ans = ev.gen(model, tok, f"问：{q}\n答：", max_new=int(it.get("max_tok") or 96))
        try:
            v = ev.judge_item(it, ans)
            ok = bool(v.get("ok")) if isinstance(v, dict) else bool(v)
        except Exception:
            ok = False
        d = it["dim"]
        n_by[d] += 1
        ok_by[d] += int(ok)
        recs.append({"id": it.get("id"), "dim": d, "q": q, "answer": ans, "ok": ok})
        if i % 20 == 0:
            print(f"  {i}/{len(items)} · {time.time()-t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"model": os.path.basename(a.ckpt), "bench": "en150",
               "dims": {d: {"n": n_by[d], "ok": ok_by[d]} for d in n_by},
               "total": {"n": sum(n_by.values()), "ok": sum(ok_by.values())},
               "records": recs},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== 英文 150 ===")
    for d in n_by:
        print(f"  {d:12s} {ok_by[d]:>3}/{n_by[d]:<3} {ok_by[d]/n_by[d]*100:5.1f}%")
    tot_ok, tot_n = sum(ok_by.values()), sum(n_by.values())
    print(f"  {'TOTAL':12s} {tot_ok:>3}/{tot_n:<3} {tot_ok/tot_n*100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
