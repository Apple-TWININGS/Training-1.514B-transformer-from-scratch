# -*- coding: utf-8 -*-
"""多选题基准适配器：CMMLU / C-Eval / 任意 A-D 四选一（2026-11-18）

为什么单独写：我们的 610 是**生成式 + 逐题 check**，而 CMMLU/C-Eval 是**四选一**。
这里用「5-shot 提示 + 生成一个字母」来对齐，判据只看模型吐出的第一个 A–D（对不上再退回选项文本匹配）。

用法（021，GPU）：
  python ops/eval/_eval_mcq.py --ckpt /root/autodl-tmp/ckpt1p5/sft_v4.pt \
      --data /root/autodl-tmp/mcq --bench cmmlu --subjects 8 --limit 30 --batch 4 \
      --out /root/autodl-tmp/mcq/sft_v4_cmmlu.json
"""
from __future__ import annotations

import argparse
import cmath  # noqa: F401  (占位，避免某些环境报缺失)
import collections
import csv
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from research.pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOK_PATH = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

EOS = 1
LETTERS = "ABCD"


def build(ckpt_path) -> tuple[object, object]:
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
    cfg["vocab"], cfg["d"] = int(tok_w.shape[0]), int(tok_w.shape[1])
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    n_head = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0]
              if "blocks.0.mlp.fc.weight" in m else m["blocks.0.mlp.w1.weight"].shape[0])
    tie = bool(cfg.get("tie", False))
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=n_head,
                   n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=tie)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    tokenizer = Tokenizer.from_file(TOK_PATH)
    return model.eval().cuda(), tokenizer


@torch.no_grad()
def gen_batch(model, tok, prompts: list[str], max_new: int = 8) -> list[str]:
    ids = [tok.encode(p).ids[-2048:] for p in prompts]
    L = max(len(x) for x in ids)
    X = torch.full((len(ids), L), EOS, dtype=torch.long)
    for i, x in enumerate(ids):
        X[i, L - len(x):] = torch.tensor(x)
    X = X.cuda()
    out = [[] for _ in ids]
    for _ in range(max_new):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(X)
        nxt = logits[:, -1].float().argmax(-1)
        X = torch.cat([X, nxt[:, None]], 1)
        for i, t in enumerate(nxt.tolist()):
            out[i].append(t)
    return [tok.decode(o) for o in out]


@torch.no_grad()
def _logprob(model, tok, prompts: list[str], conts: list[str]) -> list[float]:
    """sum log p(cont | prompt)，长度不做归一（选项都很短，差异可忽略）。"""
    ids_p = [tok.encode(p).ids[-1600:] for p in prompts]
    ids_c = [tok.encode(c).ids[:24] for c in conts]
    L = max(len(p) + len(c) for p, c in zip(ids_p, ids_c))
    X = torch.full((len(prompts), L), EOS, dtype=torch.long)
    Y = torch.full((len(prompts), L), -100, dtype=torch.long)
    for i, (p, c) in enumerate(zip(ids_p, ids_c)):
        seq = p + c
        X[i, L - len(seq):] = torch.tensor(seq)
        Y[i, L - len(c):] = torch.tensor(c)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(X.cuda())
    lp = torch.log_softmax(logits.float(), -1)
    tok_lp = lp.gather(-1, Y.clamp(min=0)[..., None].cuda()).squeeze(-1)
    mask = (Y != -100).cuda()
    return (tok_lp * mask).sum(-1).tolist()


def score_options(model, tok, prompts: list[str], chunk: list[dict]) -> list[str]:
    """对每题 4 个选项分别算 logprob，返回得分最高的字母（批量展平成 4N 条）。"""
    flat_p, flat_c = [], []
    for p, q in zip(prompts, chunk):
        for k in "ABCD":
            flat_p.append(p)
            flat_c.append(" " + str(q.get(k, "")))
    scores = _logprob(model, tok, flat_p, flat_c)
    #: 按选项 token 数归一 —— 不归一会长选项吃亏（实测 PTTB 上会把分数压到随机线以下）
    lens = [max(1, len(tok.encode(c).ids)) for c in flat_c]
    norm = [s / n for s, n in zip(scores, lens)]
    out = []
    for i in range(len(chunk)):
        s = norm[4 * i:4 * i + 4]
        out.append(LETTERS[max(range(4), key=lambda j: s[j])])
    return out


def load_cmmlu(data_dir: pathlib.Path, limit: int) -> dict[str, dict]:
    """CMMLU 解压后是 cmmlu/{dev,test}/<subject>.csv。"""
    base = data_dir / "cmmlu"
    out = {}
    for csvf in sorted((base / "test").glob("*.csv")):
        subj = csvf.stem
        devf = base / "dev" / f"{subj}.csv"
        with open(csvf, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        dev = []
        if devf.is_file():
            with open(devf, encoding="utf-8") as f:
                dev = list(csv.DictReader(f))
        out[subj] = {"dev": dev, "test": rows[:limit] if limit else rows}
    return out


def load_ceval(data_dir: pathlib.Path, limit: int) -> dict[str, dict]:
    import pandas as pd
    out = {}
    for d in sorted((data_dir / "ceval").iterdir()):
        if not d.is_dir():
            continue
        val = list(d.glob("val-*.parquet"))
        dev = list(d.glob("dev-*.parquet"))
        if not val:
            continue
        v = pd.read_parquet(val[0]).to_dict("records")
        dv = pd.read_parquet(dev[0]).to_dict("records") if dev else []
        out[d.name] = {"dev": dv, "test": v[:limit] if limit else v}
    return out


def render(row: dict, shots: list[dict]) -> str:
    lines = []
    for s in shots:
        opts = "".join(f"{LETTERS[i]}. {s[k]}\n" for i, k in enumerate("ABCD"))
        lines.append(f"问：{s['Question']}\n{opts}答案：{s['Answer']}\n")
    opts = "".join(f"{LETTERS[i]}. {row[k]}\n" for i, k in enumerate("ABCD"))
    lines.append(f"问：{row['Question']}\n{opts}\n只输出正确选项的字母（A/B/C/D），不要解释。\n答案：")
    return "\n".join(lines)


def parse_letter(text: str, row: dict | None = None) -> str:
    """先找字母；找不到再退回「选项原文匹配」（模型常直接答内容而不是字母）。"""
    head = text.strip()[:16].upper()
    for ch in head:
        if ch in LETTERS:
            return ch
    if row:
        body = text.strip()
        for i, k in enumerate("ABCD"):
            opt = str(row.get(k, "")).strip()
            if opt and opt in body:
                return LETTERS[i]
    return "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--bench", default="cmmlu", choices=["cmmlu", "ceval"])
    ap.add_argument("--subjects", type=int, default=8)
    ap.add_argument("--limit", type=int, default=30, help="每科题数上限，0=全部")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", default="gen", choices=["gen", "logprob"],
                    help="gen=自由生成字母（有位置偏置）；logprob=按每个选项的 logprob 取 argmax")
    a = ap.parse_args()

    data_dir = pathlib.Path(a.data)
    print(f"[{time.strftime('%H:%M:%S')}] 载入 {a.bench} …", flush=True)
    data = load_cmmlu(data_dir, a.limit) if a.bench == "cmmlu" else load_ceval(data_dir, a.limit)
    subs = list(data)[: a.subjects] if a.subjects else list(data)
    print(f"  {len(data)} 科，本次跑 {len(subs)} 科 ×{a.limit} 题", flush=True)

    print("载入模型 …", flush=True)
    model, tok = build(a.ckpt)
    rnd = random.Random(7)
    per, rows_out = {}, []
    for si, subj in enumerate(subs, 1):
        d = data[subj]
        shots = rnd.sample(d["dev"], min(a.shots, len(d["dev"]))) if d["dev"] else []
        qs = d["test"]
        ok = 0
        for i in range(0, len(qs), a.batch):
            chunk = qs[i:i + a.batch]
            prompts = [render(q, shots) for q in chunk]
            if a.score == "logprob":
                outs = score_options(model, tok, prompts, chunk)
            else:
                outs = gen_batch(model, tok, prompts)
            for q, o in zip(chunk, outs):
                pred = parse_letter(o, q)
                gold = str(q["Answer"]).strip().upper()[:1]
                good = pred == gold
                ok += good
                rows_out.append({"subject": subj, "q": q["Question"][:80], "gold": gold,
                                 "pred": pred, "raw": o[:20], "ok": good})
        per[subj] = {"n": len(qs), "ok": ok, "acc": round(100 * ok / max(1, len(qs)), 1)}
        print(f"  [{si}/{len(subs)}] {subj:28s} {ok:3d}/{len(qs):3d} = {per[subj]['acc']:5.1f}%", flush=True)

    macro = sum(v["acc"] for v in per.values()) / max(1, len(per))
    tot_n = sum(v["n"] for v in per.values())
    tot_ok = sum(v["ok"] for v in per.values())
    pred_dist = dict(collections.Counter(r["pred"] for r in rows_out))
    print(f"  预测分布: {pred_dist}")
    res = {"ckpt": a.ckpt, "bench": a.bench, "pred_dist": pred_dist, "rows": rows_out,
           "subjects": per, "macro_acc": round(macro, 1),
           "micro_acc": round(100 * tot_ok / max(1, tot_n), 1), "n": tot_n,
           "random_baseline": 25.0, "shots": a.shots, "limit_per_subject": a.limit}
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n宏观平均 {macro:.1f}% · 微平均 {res['micro_acc']}% · 随机基线 25%")
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
