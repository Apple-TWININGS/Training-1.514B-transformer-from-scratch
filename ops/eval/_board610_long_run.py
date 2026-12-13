# -*- coding: utf-8 -*-
"""610-long v1 答卷生成（结构化长答版；判分仍走 dist/judge_v5）。

用法：
  python ops/eval/_board610_long_run.py --ckpt /root/autodl-tmp/ckpt_ctv3.pt \
      --out /root/autodl-tmp/eval/board/ctv3_610long.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

BENCH = {
    "v3": dict(path=REPO / "docs/bench/610-long-v1/bench300-v3-long.json", skip_agent=True),
    "tool": dict(path=REPO / "docs/bench/610-long-v1/tool_125.json", skip_agent=False),
    "supp": dict(path=REPO / "docs/bench/610-long-v1/supp_200-long.json", skip_agent=False),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    model = ev.build(a.ckpt)
    tok = ev.TOK and __import__("tokenizers").Tokenizer.from_file(ev.TOK)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for suite, cfg in BENCH.items():
            items = json.loads(pathlib.Path(cfg["path"]).read_text(encoding="utf-8"))
            if cfg["skip_agent"]:
                items = [it for it in items if it.get("dim") != "agent"]
            if a.limit:
                items = items[:a.limit]
            print(f"{suite}: {len(items)} 题", flush=True)
            for it in items:
                ans = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=int(it.get("max_tok") or 512))
                f.write(json.dumps({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"),
                                    "q": it["q"], "text": ans}, ensure_ascii=False) + "\n")
                n += 1
                if n % 50 == 0:
                    print(f"  {n} 题 · {time.time()-t0:.0f}s", flush=True)
    print(json.dumps({"ckpt": os.path.basename(a.ckpt), "rows": n, "out": str(out),
                      "secs": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
