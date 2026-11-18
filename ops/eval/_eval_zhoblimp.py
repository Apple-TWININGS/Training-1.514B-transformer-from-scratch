# -*- coding: utf-8 -*-
"""ZhoBLiMP 中文最小对评测（2026-11-18）

数据集：HF `Junrui1202/zhoblimp`，118 个子任务 × 300 对，字段
`sentence_good`（合语法）/ `sentence_bad`（不合语法）。
判据：**不给上下文**，比较两句的 sum log p；好句分数高 = 判对。
另报「按 token 归一」的版本（长句天然 logprob 更低，先看未归一是因为 ZhoBLiMP 的标准做法是成对比较）。

用法（051，GPU）：
  python ops/eval/_eval_zhoblimp.py --data /root/autodl-tmp/zhoblimp \
      --ckpt /root/autodl-tmp/sft_v4.pt --batch 16 --out /root/autodl-tmp/zhoblimp/sft_v4.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from research.pretrain500 import GPT500  # noqa: E402

TOK_PATH = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1


def build(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    pref = ("module._orig_mod.", "module.", "_orig_mod.")
    if any(str(k).startswith(pref) for k in m):
        m = {str(k): v for k, v in m.items()}
        for p in pref:
            if any(k.startswith(p) for k in m):
                m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(arch, dict):
        cfg.update(arch)
        for a, b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if a in arch:
                cfg[b] = int(arch[a])
    tok_w = m["tok_emb.weight"]
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    n_head = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0]
              if "blocks.0.mlp.fc.weight" in m else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=int(tok_w.shape[0]), d=int(tok_w.shape[1]), n_layer=layers,
                   n_head=n_head, n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda(), Tokenizer.from_file(TOK_PATH)


@torch.no_grad()
def seq_logprob(model, tok, sents: list[str]) -> list[tuple[float, int]]:
    """返回每句的 (sum log p, token 数)；句首不加 BOS，直接算句内条件概率。"""
    ids = [tok.encode(s).ids for s in sents]
    L = max(2, max(len(x) for x in ids))
    X = torch.full((len(ids), L), EOS, dtype=torch.long)
    Y = torch.full((len(ids), L), -100, dtype=torch.long)
    for i, x in enumerate(ids):
        X[i, L - len(x):] = torch.tensor(x)
        Y[i, L - len(x):] = torch.tensor(x)
        #: 第一个 token 没有上文，不计入（只算条件部分）
        Y[i, L - len(x)] = -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(X.cuda())
    lp = torch.log_softmax(logits.float(), -1)
    tok_lp = lp.gather(-1, Y.clamp(min=0)[..., None].cuda()).squeeze(-1)
    mask = (Y != -100).cuda()
    s = (tok_lp * mask).sum(-1).tolist()
    n = mask.sum(-1).tolist()
    return list(zip(s, n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="含 118 个子目录 parquet 的根目录")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="每个子任务最多几对（0=全部 300）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import pandas as pd
    root = pathlib.Path(a.data)
    files = sorted(root.glob("*/*.parquet"))
    print(f"[{time.strftime('%H:%M:%S')}] 子任务 {len(files)} 个", flush=True)
    model, tok = build(pathlib.Path(a.ckpt))
    print(f"[{time.strftime('%H:%M:%S')}] 模型就绪，开始打分", flush=True)

    per, rows = {}, []
    for fi, f in enumerate(files, 1):
        df = pd.read_parquet(f)
        if a.limit:
            df = df.head(a.limit)
        good = df["sentence_good"].tolist()
        bad = df["sentence_bad"].tolist()
        ok = ok_norm = 0
        for i in range(0, len(df), a.batch):
            g, b = good[i:i + a.batch], bad[i:i + a.batch]
            res = seq_logprob(model, tok, g + b)
            gs, bs = res[:len(g)], res[len(g):]
            for (sg, ng), (sb, nb) in zip(gs, bs):
                good_wins = sg > sb
                norm_wins = (sg / max(ng, 1)) > (sb / max(nb, 1))
                ok += good_wins
                ok_norm += norm_wins
        per[f.stem] = {"n": len(df), "acc": round(100 * ok / len(df), 1),
                       "acc_norm": round(100 * ok_norm / len(df), 1)}
        if fi % 10 == 0 or fi == len(files):
            print(f"  [{fi}/{len(files)}] {f.stem:34s} {per[f.stem]['acc']:5.1f}%", flush=True)

    macro = sum(v["acc"] for v in per.values()) / len(per)
    macro_n = sum(v["acc_norm"] for v in per.values()) / len(per)
    n_tot = sum(v["n"] for v in per.values())
    res = {"ckpt": a.ckpt, "subtasks": per, "macro_acc": round(macro, 1),
           "macro_acc_norm": round(macro_n, 1), "n_pairs": n_tot,
           "chance": 50.0, "note": "acc=sum logprob 比较；acc_norm=按 token 归一"}
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n宏观 acc {macro:.1f}% · 归一后 {macro_n:.1f}% · 随机 50% · {n_tot} 对")
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
