# -*- coding: utf-8 -*-
"""外部基座的同套评测（HF 模型）：300 题两张卷 + 读文档 36 题。

为什么必须有它：判断「1B 到底行不行」（当时的说法是「1B/25B」，那个 25B 预算已由 20.6B
取代、并以 35,100 tok/s 实测落定），不能只说"比我们 500M 好"——
得和**同代外部基座**放同一把尺子上。所以这个脚本只做一件事：
把 HF 模型套进 `research/bench_judge` 与 `docs/bench/doc_bench.json` 的判据里，
输出与 `/board` 完全同口径的分数。

用法（在 GPU 机器上）：
    python ops/_bench_hf.py --model Qwen/Qwen2.5-1.5B --name "Qwen2.5-1.5B" --device cuda
    python ops/_bench_hf.py --model <local dir> --name X --only doc
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops"))

from research.bench_judge import judge_item, score_dim_eq, score_strict  # noqa: E402
from ops._doc_probe import TOOL_DOC, call_of, judge  # noqa: E402


def load(model_id: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.to(device).eval()
    return tok, model


def gen(tok, model, prompt: str, n: int, device: str) -> str:
    import torch
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", choices=["bench", "doc", ""], default="")
    ap.add_argument("--n-final", type=int, default=200)
    ap.add_argument("--n-mid", type=int, default=128)
    ap.add_argument("--n-doc", type=int, default=96)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name = a.name or pathlib.Path(a.model).name
    tok, model = load(a.model, a.device)
    print(f"{name} · device {a.device}")

    rows = {"name": name}
    #: ---- 期末 118 / 期中 219（与榜单同一判据、同一剔题规则）
    if a.only in ("", "bench"):
        from research.bench_judge import trained_qids
        final = {it["id"]: it for it in json.loads(
            (ROOT / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
        #: ⚠️ bench200.json 是**列表**（每个元素带 id），不是字典 —— 第一版写成 `.items()`
        #: 直接 AttributeError。这里统一转成 {id: item}。
        _core = json.loads((ROOT / "docs/bench/bench200.json").read_text(encoding="utf-8"))
        _trained = trained_qids()
        mid = {it["id"]: it for it in _core if it["id"] not in _trained}

        for tag, items, nmax in (("final", final, a.n_final), ("midterm", mid, a.n_mid)):
            recs = {}
            for q, it in items.items():
                text = gen(tok, model, f"问：{it['q']}\n答：", min(nmax, it.get("max_tok", nmax)),
                           a.device)
                recs[q] = {"qid": q, "text": text, "stop_why": "full"}
            eq, _ = score_dim_eq(items, recs)
            ok, n = score_strict(items, recs)
            rows[tag] = {"dimeq": round(eq, 1), "strict": round(100 * ok / n, 1) if n else 0.0,
                         "strict_n": f"{ok}/{n}"}
            print(f"  {tag}: 维度等权 {eq:5.1f}% · 逐题 {ok}/{n}")

    #: ---- 读文档 36 题（单轮口径，和 `_doc_probe.py` 一致）
    if a.only in ("", "doc"):
        idx = json.loads((ROOT / "docs/doc-index/index.json").read_text(encoding="utf-8"))
        lines = json.loads((ROOT / "docs/doc-index/lines.json").read_text(encoding="utf-8"))
        items = json.loads((ROOT / "docs/bench/doc_bench.json").read_text(encoding="utf-8"))["items"]
        by = {}
        for it in items:
            text = gen(tok, model, TOOL_DOC.replace("{q}", it["q"]), a.n_doc, a.device)
            v = judge(it, text, call_of(text), idx, lines)
            by.setdefault(it["kind"], [0, 0])
            by[it["kind"]][1] += 1
            by[it["kind"]][0] += bool(v["ok"])
        rows["doc"] = {k: f"{v[0]}/{v[1]}" for k, v in by.items()}
        for k, v in by.items():
            print(f"  doc/{k}: {v[0]}/{v[1]}")

    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"→ {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
