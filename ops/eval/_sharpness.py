# -*- coding: utf-8 -*-
"""基座「尖锐度」探针（2026-11-22）

假设（老 Agent）：78% 基座 loss 更低、分布更尖，同样的 lr 只挪动一点点 → SFT 学不到格式；
56.7% 基座分布更平 → 容易被塑形 → 209。

可测的三条：
  H1 熵：同一批固定文本上，78% 的下一 token 熵显著低于 60%/56.7%
  H2 置信：top-1 概率更高、top-10 质量更集中
  H3 可迁移性（要跑 SFT 才知道）：同 lr 下，78% 的 loss 下降更慢

用法（CPU 也行，单次前向）：
  python ops/eval/_sharpness.py --ckpts a=/path/a.pt b=/path/b.pt --threads 96
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch
from tokenizers import Tokenizer

CAND_REPO = [pathlib.Path("/root/cmp"), pathlib.Path("/root/repo"),
             pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")]
for _c in CAND_REPO:
    if (_c / "research" / "pretrain500.py").exists():
        sys.path.insert(0, str(_c))
        break
from research.pretrain500 import GPT500  # noqa: E402

TOK = ["/root/autodl-tmp/tokenizer65k/tokenizer.json",
       "/root/repo/tokenizer65k/tokenizer.json",
       r"E:\checkpoints\tokenizer65k\tokenizer.json"]

#: 固定文本：一段中文说明 + 一段对话 + 一段代码（用来观察分布形状，不用来评分）
TEXTS = [
    "合同生效后，双方应当按照约定履行义务；一方违约的，应当承担继续履行、采取补救措施或者赔偿损失等违约责任。",
    "问：最近工作压力大，晚上总睡不着，有什么办法吗？\n答：",
    "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):",
]


def build(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    pref = ("module._orig_mod.", "module.", "_orig_mod.")
    m = {str(k): v for k, v in m.items()}
    for p in pref:
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    #: head_dim 从 q_norm 的形状读（1.5B 是 144，不是 64）；没有再退回 meta / 64
    qn = m.get("blocks.0.attn.q_norm.weight")
    head_dim = int(qn.shape[0]) if qn is not None else 0
    n_head = int(cfg.get("heads") or (wq.shape[0] // head_dim if head_dim else wq.shape[0] // 64))
    if not head_dim:
        head_dim = wq.shape[0] // n_head
    n_kv = int(cfg.get("kv_heads") or max(1, round(n_head * wk.shape[0] / wq.shape[0])))
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    wpe = m.get("wpe.weight")
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=layers, n_head=n_head,
                   n_kv=n_kv,
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def stats(model, tok, text: str) -> dict:
    ids = tok.encode(text).ids
    x = torch.tensor([ids], device=next(model.parameters()).device)
    logits = model(x)
    logits = logits[0] if isinstance(logits, tuple) else logits
    lg = logits[0].float()
    logp = torch.log_softmax(lg, dim=-1)
    p = logp.exp()
    ent = float(-(p * logp).sum(-1).mean())
    top1 = float(p.max(-1).values.mean())
    top10 = float(torch.topk(p, 10, dim=-1).values.sum(-1).mean())
    ce = float(-logp[torch.arange(len(ids)), x[0]].mean())
    return {"entropy": ent, "top1": top1, "top10": top10, "ce": ce}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = next(Tokenizer.from_file(p) for p in TOK if pathlib.Path(p).exists())

    print(f"{'检查点':<28}{'平均熵':>9}{'top1':>8}{'top10':>8}{'CE':>9}")
    for spec in a.ckpts:
        name, path = spec.split("=", 1)
        model = build(path, a.device)
        rows = [stats(model, tok, t) for t in TEXTS]
        n = len(rows)
        print(f"{name:<28}{sum(r['entropy'] for r in rows)/n:>9.3f}"
              f"{sum(r['top1'] for r in rows)/n:>8.3f}"
              f"{sum(r['top10'] for r in rows)/n:>8.3f}"
              f"{sum(r['ce'] for r in rows)/n:>9.3f}", flush=True)
        del model


if __name__ == "__main__":
    main()
