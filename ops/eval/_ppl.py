# -*- coding: utf-8 -*-
"""困惑度（PPL）评测：在固定 held-out 文本上算 exp(平均 token NLL)。

held-out 文本 = 610 题库（v3 285 + 工具 125 + 知识/英语/翻译 200）+ letter30 + en150 的题面，
这些题面与训练数据零重合（见 README 判据章节），因此可当作 OOD 文本。

用法（002）：
  /root/miniconda3/bin/python ops/eval/_ppl.py --ckpt <ckpt.pt> --name v11v2 --out /root/autodl-tmp/eval/ppl_<name>.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import time

import torch
from tokenizers import Tokenizer

EV = "/root/repo/ops/eval/_eval610.py"


def load_ev():
    spec = importlib.util.spec_from_file_location("ev610", EV)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def prose_text(root: pathlib.Path) -> str:
    return (root / "ops/eval/_ppl_prose.txt").read_text(encoding="utf-8")


def bench_text(root: pathlib.Path) -> str:
    qs: list[str] = []
    for rel in ["docs/bench/bench300-v3-1123.json",
                "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json",
                "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json",
                "docs/bench/letter30.json", "docs/bench/bench_en_150.json"]:
        p = root / rel
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("items") if isinstance(d, dict) else d
        for it in items:
            q = it.get("q") or it.get("prompt") or ""
            if q:
                qs.append(q.strip())
    return "\n".join(qs)


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=60000)
    ap.add_argument("--corpus", default="both", choices=["bench", "prose", "both"])
    a = ap.parse_args()
    ev = load_ev()
    root = pathlib.Path("/root/repo")
    tok = Tokenizer.from_file(ev.TOK)
    text = bench_text(root)
    model = ev.build(a.ckpt)
    model.eval()
    res = {"name": a.name, "ckpt": a.ckpt}

    def score(text: str, tag: str) -> dict:
        ids = tok.encode(text).ids[: a.max_tokens]
        nll_sum, n_tok = 0.0, 0
        windows = [(i, min(i + a.seq, len(ids))) for i in range(0, max(1, len(ids) - 1), a.stride)]
        for start, end in windows:
            x = torch.tensor([ids[start:end]], dtype=torch.long, device="cuda")
            if x.size(1) < 2:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            lp = torch.log_softmax(logits[0, :-1].float(), dim=-1)
            tgt = x[0, 1:]
            nll_sum += float(-lp.gather(1, tgt.unsqueeze(1)).squeeze(1).sum())
            n_tok += tgt.numel()
        nll = nll_sum / max(1, n_tok)
        return {f"{tag}_tokens": n_tok, f"{tag}_windows": len(windows),
                f"{tag}_nll": round(nll, 4), f"{tag}_ppl": round(math.exp(nll), 3)}

    t0 = time.time()
    if a.corpus in ("bench", "both"):
        res.update(score(bench_text(root), "bench"))
    if a.corpus in ("prose", "both"):
        res.update(score(prose_text(root), "prose"))
    res["seconds"] = round(time.time() - t0, 1)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
