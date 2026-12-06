# -*- coding: utf-8 -*-
"""610 题口径评测：v3 285（去 14 道工具题）+ 工具 125 + 知识/英文/翻译 200（2026-11-13）

与 `_eval500.py`（599 口径）的区别：
  · v3 剔除 dim=='agent' 的 14 题
  · 工具卷用 tool_125.json（125 题，8 子类）
  · supp_200 不变
输出：/root/autodl-tmp/eval/<name>_610.json + 三份 jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from research.bench_judge import judge_item      # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
BENCH = {
    "v3": "/root/repo/docs/bench/bench300-v3.json",
    "tool": "/root/autodl-tmp/bench/tool_125.json",
    "supp": "/root/autodl-tmp/bench/supp_200.json",
    "trick": "/root/autodl-tmp/bench/trick_20.json",
}
EOS = 1
DEVICE = os.environ.get("EVAL_DEVICE", "cuda")
EVAL_DTYPE = os.environ.get("EVAL_DTYPE", "")


def build(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    #: 2026-11-16：先剥 compile/DDP 前缀，再取 tok（否则 KeyError: 'tok_emb.weight'）
    _pref = ("module._orig_mod.", "module.", "_orig_mod.")
    if any(str(k).startswith(_pref) for k in m):
        m = {str(k): v for k, v in m.items()}
        for _p in _pref:
            if any(k.startswith(_p) for k in m):
                m = {k[len(_p):] if k.startswith(_p) else k: v for k, v in m.items()}
    cfg = dict(cfg or {})
    _arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(_arch, dict):
        for _k, _v in _arch.items():
            cfg[_k] = _v
        for _a, _b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if _a in _arch:
                cfg[_b] = int(_arch[_a])
    if "tie" not in cfg:
        _te, _hd = m.get("tok_emb.weight"), m.get("head.weight")
        cfg["tie"] = bool(_te is not None and _hd is not None
                          and _te.shape == _hd.shape
                          and torch.equal(_te.float(), _hd.float()))
    tok = m["tok_emb.weight"]
    #: 2026-11-16：1.5B 的 ckpt 是 compile+DDP 存的，键带 module._orig_mod.
    _pref = ("module._orig_mod.", "module.", "_orig_mod.")
    if any(str(k).startswith(_pref) for k in m):
        m = {str(k): v for k, v in m.items()}
        for _p in _pref:
            if any(k.startswith(_p) for k in m):
                m = {k[len(_p):] if k.startswith(_p) else k: v for k, v in m.items()}
    #: 顶层 arch 优先（n_head/n_kv/n_layer 映射）
    _arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(_arch, dict):
        for _k, _v in _arch.items():
            cfg[_k] = _v
        for _a, _b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if _a in _arch:
                cfg[_b] = int(_arch[_a])
        if "tie" not in cfg:
            _te, _hd = m.get("tok_emb.weight"), m.get("head.weight")
            cfg["tie"] = bool(_te is not None and _hd is not None
                              and _te.shape == _hd.shape
                              and torch.equal(_te.float(), _hd.float()))
    cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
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
    _dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(EVAL_DTYPE, torch.float32)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.to(_dt)
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().to(DEVICE if (DEVICE == "cpu" or torch.cuda.is_available()) else "cpu").to(_dt)


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 256, ban: int = 3) -> str:
    # 2026-11-16: 接 KV cache（原来每步重算整段 = O(T^2)，1.5B 上只有 0.11 题/s）
    ids = tok.encode(prompt).ids
    out = list(ids)
    recent = {}
    dev = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=dev)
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
        x = torch.tensor([nxt], dtype=torch.long, device=dev).view(1, 1)
    return tok.decode(out[len(ids):])


def load_items(path, drop_dims=()):
    d = json.load(open(path, encoding="utf-8"))
    items = d if isinstance(d, list) else (d.get("items") or d.get("questions") or [])
    return [it for it in items
            if (it.get("q") or it.get("prompt")) and it.get("dim") not in drop_dims]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    name = os.path.basename(a.ckpt).replace(".pt", "")
    print(f"模型 {name} · {sum(p.numel() for p in model.parameters())/1e6:.0f}M", flush=True)

    plan = [("v3", load_items(BENCH["v3"], drop_dims=("agent",))),
            ("tool", load_items(BENCH["tool"])),
            ("supp", load_items(BENCH["supp"]))]
    #: 2026-11-15：常识陷阱 20 题单独跑、单独报（不计入 610，保证历史可比）
    if os.path.isfile(BENCH["trick"]):
        plan.append(("trick", load_items(BENCH["trick"])))
    summary, total_ok, total_n = {}, 0, 0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for suite, items in plan:
        t0 = time.time()
        ok, recs = 0, []
        for i, it in enumerate(items, 1):
            q = it.get("q") or it.get("prompt")
            ans = gen(model, tok, f"问：{q}\n答：", max_new=min(int(it.get("max_tok") or 256), 256))
            try:
                v = judge_item(it, ans)
            except Exception as e:
                v = {"ok": False, "why": f"judge error {type(e).__name__}"}
            ok += 1 if v.get("ok") else 0
            recs.append({"qid": it.get("id") or i, "dim": it.get("dim"), "q": q,
                         "text": ans, "ok": bool(v.get("ok")), "why": v.get("why", "")})
            if i % 50 == 0:
                print(f"  [{suite}] {i}/{len(items)} · {ok}/{i} · {i/(time.time()-t0):.2f} 题/s", flush=True)
        summary[suite] = {"n": len(items), "ok": ok, "rate": ok / max(1, len(items))}
        if suite != "trick":          #: 610 口径不含 trick
            total_ok += ok
            total_n += len(items)
        with open(a.out.replace(".json", f"_{suite}.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["total"] = {"n": total_n, "ok": total_ok, "rate": total_ok / max(1, total_n)}
    json.dump({"model": name, "protocol": "610", "suites": summary},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n=== 610 口径 ===")
    for k, v in summary.items():
        print(f"  {k:<6}{v['ok']:>4}/{v['n']:<4}{v['rate']:>7.1%}")
    print(f"  合计  {total_ok}/{total_n} = {total_ok/max(1,total_n):.1%}")
    if "trick" in summary:
        tv = summary["trick"]
        print(f"  常识陷阱 {tv['ok']}/{tv['n']} = {tv['rate']:.1%}"
              f"（独立计数，不计入 610）")


if __name__ == "__main__":
    main()
