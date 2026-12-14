# -*- coding: utf-8 -*-
"""610 RAG 评测（带门控）：只在「领域/法律意图 + 检索置信度够」时走 RAG，其余题走裸模型。

相对 2026-12-15 的 `/root/_rag_610_eval.py`（全量套 RAG 提示词）：
  · 全量 RAG 会把 safety/code/creative/translation 等维拖垮（v6 340→301、ctV3 338→295）；
  · 这里改用 `should_use_rag()`：dim=='domain'（或生产用意图正则）且 BM25 顶分≥min-score、
    idf 覆盖率≥min-cov 才挂资料；资料题用 `build_prompt(..., soft=...)`，其余题用
    `问：{q}\\n答：`（与 `_board610_run.py` 完全一致，保证可比）。
用法：
  python ops/eval/_rag_610_eval.py --ckpt /root/autodl-tmp/ckpt_sft_v6.pt --name v6 \
      --out /root/autodl-tmp/eval/board/v6_rag_gated_610.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="/root/rag/index.json")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--gate", type=int, default=1)
    ap.add_argument("--min-score", type=float, default=25.0)
    ap.add_argument("--min-cov", type=float, default=0.20)
    ap.add_argument("--soft-prompt", action="store_true")
    a = ap.parse_args()

    rag = _load("rag", REPO / "ops/gen/rag_answer.py")
    ev = _load("ev610", REPO / "ops/eval/_eval610.py")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(ev.TOK)
    idx = json.loads(pathlib.Path(a.index).read_text(encoding="utf-8"))
    bm = rag.BM25(idx)
    print("index chunks", len(idx["chunks"]), flush=True)
    bench = [("v3", REPO / "docs/bench/bench300-v3-1123.json", True),
             ("tool", REPO / "dist/20261122/bench/tool_125.json", False),
             ("supp", REPO / "dist/20261122/bench/supp_200.json", False)]
    model = ev.build(a.ckpt)
    model.eval()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = n_rag = 0
    with out.open("w", encoding="utf-8") as f:
        for suite, path, skip in bench:
            items = json.loads(path.read_text(encoding="utf-8"))
            if skip:
                items = [it for it in items if it.get("dim") != "agent"]
            for it in items:
                q = it["q"]
                dim = it.get("dim")
                hits = bm.search(q, a.topk)
                if a.gate:
                    use_rag, s1, cov = rag.should_use_rag(
                        q, hits, bm, dim=dim, min_score=a.min_score, min_cov=a.min_cov)
                else:
                    use_rag, s1, cov = bool(hits), (float(hits[0][0]) if hits else 0.0), 0.0
                prompt = rag.build_prompt(q, hits, soft=a.soft_prompt) if use_rag else f"问：{q}\n答："
                ans = ev.gen(model, tok, prompt, max_new=int(it.get("max_tok") or 96))
                f.write(json.dumps({"suite": suite, "qid": int(it["id"]), "dim": dim, "q": q,
                                    "text": ans, "rag": use_rag, "s1": round(s1, 2),
                                    "cov": round(cov, 3)}, ensure_ascii=False) + "\n")
                n += 1
                n_rag += int(use_rag)
                if n % 50 == 0:
                    print(f"{a.name} {n} · rag {n_rag} · {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"ckpt": a.ckpt, "name": a.name, "rows": n, "rag_used": n_rag,
                      "out": str(out), "secs": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
