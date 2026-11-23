#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本机 CPU 版 610 评测（复用 _eval610 的 build/gen 逻辑，2026-11-18 07:30）

为什么单独写：`_eval610.py` 里 TOK/BENCH/sys.path 全是 `/root/...`，且 device 硬编码 cuda。
这里改成相对仓库路径 + `--device cpu`，用于补跑 s16_arm8 / s16_arm11 / L6 等旧判据的臂。

用法：
  python ops/eval/_eval610_local.py --ckpt E:\\checkpoints\\S16_arms\\s16_arm8.pt \
      --out dist/api_runs/s16_arm8_610.json --threads 16
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.pretrain500 import GPT500      # noqa: E402
from research.bench_judge import judge_item  # noqa: E402

TOK_DEFAULT = r"E:\checkpoints\tokenizer65k\tokenizer.json"
BENCH = {
    "v3": ROOT / "docs/bench/bench300-v3.json",
    "tool": pathlib.Path(r"D:\from-laptop\_bench_tool_125.json"),
    "supp": pathlib.Path(r"D:\from-laptop\_bench_supp_200.json"),
    "trick": pathlib.Path(r"D:\from-laptop\_bench_trick_20.json"),
}
EOS = 1


def build(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {}) if isinstance(ck, dict) else {}
    _pref = ("module._orig_mod.", "module.", "_orig_mod.")
    if any(str(k).startswith(_pref) for k in m):
        m = {str(k): v for k, v in m.items()}
        for _p in _pref:
            if any(k.startswith(_p) for k in m):
                m = {k[len(_p):] if k.startswith(_p) else k: v for k, v in m.items()}
    _arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(_arch, dict):
        for _k, _v in _arch.items():
            cfg[_k] = _v
        for _a, _b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if _a in _arch:
                cfg[_b] = int(_arch[_a])
    tok_w = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok_w.shape[0]), int(tok_w.shape[1])
    if "tie" not in cfg:
        _te, _hd = m.get("tok_emb.weight"), m.get("head.weight")
        cfg["tie"] = bool(_te is not None and _hd is not None and _te.shape == _hd.shape
                          and torch.equal(_te.float(), _hd.float()))
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 4096
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    n_head = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0]
              if "blocks.0.mlp.fc.weight" in m else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=n_head,
                   n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=max_seq,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def gen(model, tok, prompt: str, device: str, max_new: int = 256, ban: int = 3) -> str:
    ids = tok.encode(prompt).ids
    out = list(ids)
    recent: dict = {}
    x = torch.tensor([ids], dtype=torch.long, device=device)
    past = None
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x[:, -2048:]
        o = model(cur, past, use_cache=True)
        if isinstance(o, tuple) and len(o) == 2 and o[1] is not None:
            logits, past = o
        else:
            logits, past = (o[0] if isinstance(o, tuple) else o), None
        nt = logits[0, -1].clone()
        if len(out) >= ban - 1:
            pre = tuple(out[-(ban - 1):])
            for b in recent.get(pre, ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([nxt], dtype=torch.long, device=device).view(1, 1)
    return tok.decode(out[len(ids):])


def load_items(path: pathlib.Path, drop_dims=()):
    d = json.loads(path.read_text(encoding="utf-8"))
    items = d if isinstance(d, list) else (d.get("items") or d.get("questions") or [])
    return [it for it in items
            if (it.get("q") or it.get("prompt")) and it.get("dim") not in drop_dims]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--tok", default=TOK_DEFAULT)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tok)
    model = build(a.ckpt, a.device)
    name = os.path.basename(a.ckpt).replace(".pt", "")
    print(f"模型 {name} · {sum(p.numel() for p in model.parameters())/1e6:.0f}M · {a.device}", flush=True)

    plan = [("v3", load_items(BENCH["v3"], drop_dims=("agent",))),
            ("tool", load_items(BENCH["tool"])),
            ("supp", load_items(BENCH["supp"]))]
    if BENCH["trick"].is_file():
        plan.append(("trick", load_items(BENCH["trick"])))

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary, total_ok, total_n = {}, 0, 0
    for suite, items in plan:
        t0 = time.time()
        ok, recs = 0, []
        for i, it in enumerate(items, 1):
            q = it.get("q") or it.get("prompt")
            ans = gen(model, tok, f"问：{q}\n答：", a.device,
                      max_new=min(int(it.get("max_tok") or 256), 256))
            try:
                v = judge_item(it, ans)
            except Exception as exc:  # noqa: BLE001
                v = {"ok": False, "why": f"judge error {type(exc).__name__}"}
            ok += 1 if v.get("ok") else 0
            recs.append({"qid": it.get("id") or i, "dim": it.get("dim"), "q": q,
                         "text": ans, "ok": bool(v.get("ok")), "why": v.get("why", "")})
            if i % 50 == 0:
                print(f"  [{suite}] {i}/{len(items)} · {ok}/{i} · "
                      f"{i/max(1e-9, time.time()-t0):.2f} 题/s", flush=True)
        summary[suite] = {"n": len(items), "ok": ok, "rate": ok / max(1, len(items))}
        if suite != "trick":
            total_ok += ok
            total_n += len(items)
        with out_path.with_name(out_path.stem + f"_{suite}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["total"] = {"n": total_n, "ok": total_ok, "rate": total_ok / max(1, total_n)}
    out_path.write_text(json.dumps({"model": name, "protocol": "610", "suites": summary},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{name}: {total_ok}/{total_n} = {total_ok/max(1,total_n)*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
