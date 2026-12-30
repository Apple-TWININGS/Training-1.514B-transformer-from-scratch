# -*- coding: utf-8 -*-
"""在 **1123 判据题库**上生成一份 610 答卷（给 board610 用，不自己判分）。

为什么要单独一个脚本：`ops/eval/_eval610.py` 绑的是旧题库（docs/bench/bench300-v3.json, 299 题旧键），
而 board610 的每一行都是 **v5.6+patch+key1123b** 口径（v3 去 14 道 agent = 285 + tool 125 + supp 200）。
生成用同一套提示词与贪心解码，判分交给 `dist/judge_v5/judge.py`，避免两处口径漂移。

用法：
  python ops/eval/_board610_run.py --ckpt <CKPT_DIR>/ckpt1p5/sft_v10.pt \
      --out <CKPT_DIR>/eval/board/v10_610.jsonl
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

#: 复用 _eval610.py 里的模型构建与贪心生成（口径一致）
spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

BENCH = {
    "v3": dict(path=REPO / "docs/bench/bench300-v3-1123.json", skip_agent=True),
    "tool": dict(path=REPO / "dist/20261122/bench/tool_125.json" if (REPO / "dist/20261122/bench/tool_125.json").is_file()
                 else REPO / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json", skip_agent=False),
    "supp": dict(path=REPO / "dist/20261122/bench/supp_200.json" if (REPO / "dist/20261122/bench/supp_200.json").is_file()
                 else REPO / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json", skip_agent=False),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：每个 suite 只跑前 N 题")
    ap.add_argument("--bench-version", choices=["v1", "v2", "v3", "v3en"], default="v1",
                    help="v2/v3 replace the 140 domain items of supp with "
                         "general140_v24 (hard) / general140_v25 (balanced); "
                         "v3en also replaces the 6 Indonesian-translation items with English items")
    a = ap.parse_args()

    model = ev.build(a.ckpt)
    tok = ev.TOK and __import__("tokenizers").Tokenizer.from_file(ev.TOK)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_done = 0
    with out.open("w", encoding="utf-8") as f:
        for suite, cfg in BENCH.items():
            items = json.loads(pathlib.Path(cfg["path"]).read_text(encoding="utf-8"))
            if cfg["skip_agent"]:
                items = [it for it in items if it.get("dim") != "agent"]
            if a.bench_version in ("v2", "v3", "v3en") and suite == "supp":
                items = [it for it in items if it.get("dim") != "domain"]
                gp = REPO / "docs/bench" / ("general140_v24.jsonl"
                                             if a.bench_version == "v2"
                                             else "general140_v25.jsonl")
                items += [json.loads(x) for x in gp.read_text(encoding="utf-8").splitlines() if x.strip()]
            if a.bench_version == "v3en" and suite == "supp":
                rp = REPO / "docs/bench/translation_en_replace6.jsonl"
                repl = {int(it["id"]): it for it in
                        (json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines() if x.strip())}
                items = [repl.get(int(it["id"]), it) for it in items]
            if a.limit:
                items = items[:a.limit]
            print(f"{suite}: {len(items)} 题 ← {cfg['path'].name}", flush=True)
            for it in items:
                ans = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=int(it.get("max_tok") or 96))
                f.write(json.dumps({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"),
                                    "q": it["q"], "text": ans}, ensure_ascii=False) + "\n")
                n_done += 1
                if n_done % 50 == 0:
                    print(f"  {n_done} 题 · {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"ckpt": os.path.basename(a.ckpt), "rows": n_done, "out": str(out),
                      "secs": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
