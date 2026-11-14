# -*- coding: utf-8 -*-
"""单跑一个 suite（默认 trick 20 题）2026-11-15 06:00"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.bench_judge import judge_item   # noqa: E402
from research.pretrain500 import GPT500       # noqa: E402
from tokenizers import Tokenizer              # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
SUITES = {
    "trick": "/root/autodl-tmp/bench/trick_20.json",
    "supp": "/root/autodl-tmp/bench/supp_200.json",
    "tool": "/root/autodl-tmp/bench/tool_125.json",
}


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    wpe = m.get("wpe.weight")
    L = 0
    while f"blocks.{L}.ln1.weight" in m:
        L += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=L, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, prompt, n=120, ban=3):
    tk = Tokenizer.from_file(TOK)
    ids = tk.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(n):
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
        lg = model(x)
        lg = lg[0] if isinstance(lg, tuple) else lg
        nt = lg[0, -1].clone()
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
    return tk.decode(out[len(ids):]).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", default="trick")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    items = json.load(open(SUITES[a.suite], encoding="utf-8"))
    model = build(a.ckpt)
    name = os.path.basename(a.ckpt).replace(".pt", "")
    ok, rows = 0, []
    for it in items:
        ans = gen(model, f"问：{it['q']}\n答：", min(int(it.get("max_tok") or 120), 160))
        v = judge_item(it, ans)
        ok += 1 if v.get("ok") else 0
        rows.append({"qid": it.get("id"), "q": it["q"], "want": it.get("want"),
                     "text": ans, "ok": bool(v.get("ok"))})
    print(f"{name} · {a.suite} {ok}/{len(items)} = {ok/len(items):.0%}")
    if a.show:
        for r in rows[:a.show]:
            print(f"  [{'✅' if r['ok'] else '❌'}] {r['q'][:26]} → {r['text'][:70]}")
    out = f"/root/autodl-tmp/eval/{name}_{a.suite}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"model": name, "suite": a.suite, "ok": ok, "n": len(items), "rows": rows},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
