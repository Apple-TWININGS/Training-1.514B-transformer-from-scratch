#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""在**本机 CPU** 上跑评测，绕开上传。

为什么
------
盒子上传只有 0.2–0.3 MB/s，一个 500M 权重 1.9 GB 要 2.5 小时，而且多次中断。
但评测不需要 GPU：贪心生成 299 题 × 平均 ~50 token ≈ 1.5 万 token，
本机 16 核跑 fp32 的 500M 大约 10–30 分钟一个模型 —— 比传权重快得多。

用法
----
    python ops/eval/_bench_local_cpu.py --bench docs/bench/bench300-v3.json \
        --ckpt checkpoints\\m500l\\M500L_S10.pt --out docs/eval/runs/M500L_S10.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, ".")
from research.bench_judge import judge_item  # noqa: E402

TOK = "checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json"


def build(path: pathlib.Path):
    from research.pretrain500 import GPT500  # noqa: PLC0415

    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or {})
    m = ck["model"]
    tok = m.get("tok_emb.weight")
    if tok is not None:
        cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    cfg["layers"] = layers or cfg.get("layers", 24)
    wq, wk = m.get("blocks.0.attn.wq.weight"), m.get("blocks.0.attn.wk.weight")
    if wq is not None and wk is not None:
        nh = int(cfg.get("heads") or wq.shape[0] // 64)
        cfg["heads"] = nh
        cfg["kv_heads"] = max(1, int(round(nh * wk.shape[0] / max(wq.shape[1], 1))))
    fc = m.get("blocks.0.mlp.fc.weight")
    if fc is not None:
        cfg["hidden"] = int(fc.shape[0])
    wpe = m.get("wpe.weight")
    model = GPT500(vocab=int(cfg["vocab"]), d=int(cfg["d"]), n_layer=int(cfg["layers"]),
                   n_head=int(cfg["heads"]), n_kv=int(cfg["kv_heads"]),
                   hidden=int(cfg["hidden"]), max_seq=max(int(wpe.shape[0]) if wpe is not None else 1024, 2048),
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    head = ck.get("head")
    if isinstance(head, dict):
        sd.update({k: v.float() for k, v in head.items() if torch.is_tensor(v)})
    model.load_state_dict(sd, strict=False)
    return model.eval(), (wpe.shape[0] if wpe is not None else 1024)


def norm_ck(ck: dict) -> dict:
    if not isinstance(ck, dict):
        return ck
    out, groups = {}, []
    any_ = ck.get("any")
    if isinstance(any_, list):
        flat = []
        for g in any_:
            if isinstance(g, list):
                groups.append([str(x) for x in g])
            else:
                flat.append(str(g))
        if flat:
            out["any"] = flat
    for k in ("all", "all2"):
        for g in ck.get(k) or []:
            groups.append([str(x) for x in g] if isinstance(g, list) else [str(g)])
    if groups:
        out["all"] = groups
    for k in ("num", "regex", "not", "json", "json_any_seq", "reqs", "len_min",
              "len_max", "lines_min", "points_min", "not_name"):
        if k in ck:
            out[k] = ck[k]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tk = Tokenizer.from_file(TOK)
    items = json.loads(pathlib.Path(args.bench).read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]
    model, max_pos = build(pathlib.Path(args.ckpt))
    print(f"{pathlib.Path(args.ckpt).name} · {len(items)} 题 · max_pos {max_pos}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok_n = 0
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as fh:
        for i, it in enumerate(items, 1):
            q = str(it.get("q") or "")
            ids = [1] + tk.encode("问：" + q + "\n答：").ids
            x = torch.tensor([ids])
            gen: list[int] = []
            cap = min(int(it.get("max_tok") or 128), max_pos - 1, 256)
            with torch.no_grad():
                for _ in range(cap):
                    logits = model(x[:, -max_pos:])[:, -1, :].float()
                    nxt = int(logits.argmax(-1))
                    if nxt == 1:
                        break
                    gen.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]])], 1)
            text = tk.decode(gen, skip_special_tokens=True)
            v = judge_item({**it, "check": norm_ck(it.get("check") or {})}, text, "eos")
            ok_n += bool(v.get("ok"))
            fh.write(json.dumps({"qid": it.get("id"), "dim": it.get("dim"), "q": q,
                                 "text": text, "ok": bool(v.get("ok")),
                                 "why": v.get("why")}, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 20 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(items)} · 通过 {ok_n} · {el / 60:.1f} 分钟 · "
                      f"预计还需 {el / i * (len(items) - i) / 60:.0f} 分钟", flush=True)
    el = time.time() - t0
    print(f"完成 {len(items)} 题 · 通过 {ok_n}（{ok_n / len(items):.1%}）· {el / 60:.1f} 分钟 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
