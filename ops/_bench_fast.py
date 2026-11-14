# -*- coding: utf-8 -*-
"""快速跑榜器：直接 GPT500 + tokenizer，不走 webchat（2026-11-14 17:00）

产物字段与 `_bench_local_run.py` 完全一致，供 `_bench_leaderboard.py` 直接吃。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

REPO = pathlib.Path("/root/repo")
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1


def build(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok_w = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok_w.shape[0]), int(tok_w.shape[1])
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, tk, prompt: str, max_new: int, ban: int = 3):
    ids = tk.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(max_new):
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
    return tk.decode(out[len(ids):]), "eos" if out[-1] == EOS else "full"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/ckpt_arms500")
    ap.add_argument("--bench", default="/root/repo/docs/bench/bench200.json")
    ap.add_argument("--out-dir", default="/root/board_out")
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()

    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    print(f"题库 {len(items)} 题", flush=True)
    tk = Tokenizer.from_file(TOK)
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for arm in a.arms:
        path = pathlib.Path(a.ckpt_dir) / f"{arm}.pt"
        if not path.is_file():
            print("缺权重", path, flush=True)
            continue
        out = out_dir / f"_bench_local_{arm}.jsonl"
        done = set()
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done.add(json.loads(line)["qid"])
        todo = [it for it in items if it["id"] not in done]
        print(f"=== {arm}: 已有 {len(done)}，待跑 {len(todo)}", flush=True)
        model = build(str(path))
        t0 = time.time()
        for k, it in enumerate(todo, 1):
            cap = min(int(a.n or it.get("max_tok") or 64), int(it.get("max_tok") or a.n))
            prompt = "问：" + it["q"] + "\n答："
            text, why = gen(model, tk, prompt, cap)
            rec = {"model": arm, "qid": it["id"], "dim": it.get("dim"), "cls": it.get("cls"),
                   "q": it["q"], "text": text, "max_tok": cap, "no_repeat": 3, "tpl": "qa",
                   "prompt_exact": prompt, "stop_why": why}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                print(f"  {k}/{len(todo)} · {(time.time()-t0)/k:.2f}s/题", flush=True)
        print(f"→ {out} · 用时 {(time.time()-t0)/60:.1f} 分", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
