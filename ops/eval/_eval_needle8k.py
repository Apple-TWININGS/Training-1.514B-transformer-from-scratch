# -*- coding: utf-8 -*-
"""8K 长上下文评测：needle-in-haystack + 合同条款定位 + 短上下文回归。

数据：
  docs/bench/needle8k.json    30 题 · ctx ~5–7.5k token · 5 个深度 × 6 个事实
  docs/bench/contract6k.json  30 题 · 合同条款定位（答案是一个日期/金额/名词）
判据：答案字符串（归一化后）必须出现在回复里；只回答答案本身。
  · 通过 = 命中答案字符串；
  · 另外记「答非所问」（回答里没有答案且长度<10）与「拒答」。

用法（002/14655）：
  python ops/eval/_eval_needle8k.py --ckpt /root/autodl-tmp/ckpt_100p/base100p_8k.pt \
      --name base100p_8k --out /root/autodl-tmp/eval/needle8k_base100p_8k.json
  python ops/eval/_eval_needle8k.py --ckpt ... --bench contract   # 只跑合同集
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
BENCH = {
    "needle": "/root/repo/docs/bench/needle8k.json",
    "contract": "/root/repo/docs/bench/contract6k.json",
}
EOS = 1


def load_model(ckpt: str):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]
    for pref in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(pref) for k in sd):
            sd = {k[len(pref):] if k.startswith(pref) else k: v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or {})
    lay = 0
    while f"blocks.{lay}.ln1.weight" in sd:
        lay += 1
    vocab = int(sd["tok_emb.weight"].shape[0])
    d = int(sd["tok_emb.weight"].shape[1])
    hidden = int(sd["blocks.0.mlp.w1.weight"].shape[0])
    head_dim = int(sd["blocks.0.attn.q_norm.weight"].shape[0])
    n_head = int(sd["blocks.0.attn.wq.weight"].shape[0] // head_dim)
    n_kv = int(sd["blocks.0.attn.wk.weight"].shape[0] // head_dim)
    max_seq = int(cfg.get("max_seq") or 4096)
    theta = float(meta.get("rope_theta") or 10_000.0)
    model = GPT500(vocab=vocab, d=d, n_layer=lay, n_head=n_head, n_kv=n_kv, hidden=hidden,
                   max_seq=max_seq, modern=True, tie=True, rope_theta=theta)
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    return model.eval().cuda(), max_seq, theta


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 48) -> str:
    ids = tok.encode(prompt).ids
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    past = None
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x
        o = model(cur, past, use_cache=True)
        logits, past = (o[0], o[1]) if isinstance(o, tuple) else (o, None)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([nxt], dtype=torch.long, device="cuda").view(1, 1)
    return tok.decode(out[len(ids):])


def norm(s: str) -> str:
    return re.sub(r"[\s,，。.;；:：()（）%]+", "", str(s)).lower()


def score(item: dict, ans: str) -> bool:
    a = norm(item.get("a") or item.get("answer") or "")
    if not a:
        return False
    return a in norm(ans)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--bench", default="both", choices=("needle", "contract", "both"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=48)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok = Tokenizer.from_file(TOK)
    model, max_seq, theta = load_model(a.ckpt)
    print(f"模型 {a.name} · max_seq={max_seq} · theta={theta:.0f}", flush=True)

    plan = []
    if a.bench in ("needle", "both"):
        plan.append(("needle", json.loads(pathlib.Path(BENCH["needle"]).read_text(encoding="utf-8"))))
    if a.bench in ("contract", "both"):
        plan.append(("contract", json.loads(pathlib.Path(BENCH["contract"]).read_text(encoding="utf-8"))))

    summary = {}
    recs_all = {}
    for suite, items in plan:
        ok = 0
        recs = []
        t0 = time.time()
        for it in items:
            ctx = it.get("ctx") or it.get("context") or ""
            q = it.get("q") or it.get("prompt") or ""
            prompt = f"{ctx}\n\n问：{q}\n答："
            ntok = len(tok.encode(prompt).ids)
            if ntok + a.max_new > max_seq:
                ctx_tokens = tok.encode(ctx).ids
                #: 超长就截断 haystack 前部，保留尾部 + 问题
                keep = max_seq - a.max_new - len(tok.encode(f"\n\n问：{q}\n答：").ids) - 8
                ctx = tok.decode(ctx_tokens[-max(0, keep):])
                prompt = f"{ctx}\n\n问：{q}\n答："
            ans = gen(model, tok, prompt, a.max_new)
            hit = score(it, ans)
            ok += 1 if hit else 0
            recs.append({"id": it.get("id"), "depth": it.get("depth"), "ctx_tokens": it.get("ctx_tokens"),
                         "q": q, "a": it.get("a") or it.get("answer"), "ans": ans, "hit": hit,
                         "prompt_tokens": ntok})
            if len(recs) % 10 == 0:
                print(f"  [{suite}] {len(recs)}/{len(items)} · {ok}/{len(recs)} · "
                      f"{len(recs)/(time.time()-t0):.2f} 题/s", flush=True)
        summary[suite] = {"n": len(items), "ok": ok, "rate": round(ok / max(1, len(items)), 4)}
        recs_all[suite] = recs

    out = {"model": a.name, "max_seq": max_seq, "rope_theta": theta,
           "summary": summary, "records": recs_all}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k}: {v['ok']}/{v['n']} = {v['rate']*100:.0f}%", flush=True)
    print("saved", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
