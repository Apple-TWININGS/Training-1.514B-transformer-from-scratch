#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从任意 checkpoint 起跑 SFT（自己读 arch_cfg，不依赖 sft_modern 的固定配置）。

为什么不用 `research/sft_modern.py`
----------------------------------
它按 `--arch legacy` 走**固定默认**（d=1024），而 M500L 是 d=1280/26 层/hidden 3456，
直接 `load_state_dict` 就 `size mismatch`（2026-10-31 03:10 实测）。
这里改成**从 checkpoint 的 meta.arch_cfg 建模型**，与评测器/网页那套读法一致。

只对答案算 loss：prompt 段用 -100 遮掉（posttrain 的老口径）。

用法
----
    python ops/train/_sft_from_ckpt_051.py \
        --init /root/autodl-tmp/ckpt_base/M500L_base.pt \
        --sft /root/autodl-tmp/data/arms/arm1.json \
        --out /root/autodl-tmp/ckpt_arms/arm1.pt \
        --steps 800 --batch 8 --seq 512 --lr 2e-5
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

EOS = 1
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_from_ckpt(path: pathlib.Path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or {})
    #: 2026-11-16：1.5B 的 ckpt 是 **compile + DDP** 存下来的，键带前缀
    #: （`module._orig_mod.blocks.0...`）。不剥前缀，下面的「按权重形状反推架构」
    #: 全部落空 → KeyError: 'vocab'（冒烟第一次就撞上）。
    _m = ck["model"]
    _pref = ("module._orig_mod.", "module.", "_orig_mod.")
    if any(str(k).startswith(_pref) for k in _m):
        _m = {str(k): v for k, v in _m.items()}
        for _p in _pref:
            if any(k.startswith(_p) for k in _m):
                _m = {k[len(_p):] if k.startswith(_p) else k: v for k, v in _m.items()}
        log("已剥掉权重键前缀（compile/DDP）")
    #: 顶层 vocab / arch 作为兜底（1.5B 的 ckpt 就是这么存的）
    if "vocab" in ck and "vocab" not in cfg:
        cfg["vocab"] = int(ck["vocab"])
    if isinstance(ck.get("arch"), dict):
        #: 1.5B 的 ckpt 把完整架构放在顶层 arch 里（d/layers/heads/kv_heads/hidden/vocab）
        #: 顶层 arch 是**权威**：meta.arch_cfg 是 compile 时代写的，heads 可能是 36
        #: （d//64 推出来的），会让 q_norm 形状从 144 变成 64。
        for _k, _v in ck["arch"].items():
            cfg[_k] = _v
        #: 训练器用的是 n_layer / n_head / n_kv，SFT 这边用 layers / heads / kv_heads
        #: —— 不映射的话下面「反推」会把 heads 推成 d//64=36、q_norm 变成 64（撞过两次）
        for _a, _b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if _a in ck["arch"]:
                cfg[_b] = int(ck["arch"][_a])
        log(f"顶层 arch 已并入: {sorted(ck['arch'])}")
    elif ck.get("arch") and "arch" not in cfg:
        cfg["arch"] = str(ck["arch"])
    m = _m
    #: ⚠️ M500L.latest.pt 这类「从没做过 SFT」的基座**没有 meta**（`meta` 为 None），
    #: 只用 meta 会退回 d=1024 的默认值 → `size mismatch`（2026-10-31 03:12 实测）。
    #: 所以这里**从权重形状反推**架构，meta 只作为补充。
    tok = m.get("tok_emb.weight")
    if tok is not None and tok.dim() == 2:
        cfg["vocab"] = int(tok.shape[0])
        cfg["d"] = int(tok.shape[1])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else int(cfg.get("max_seq") or 2048)
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    if layers:
        cfg["layers"] = layers
    wq = m.get("blocks.0.attn.wq.weight")
    wk = m.get("blocks.0.attn.wk.weight")
    if wq is not None and wk is not None:
        d = int(wq.shape[0])
        kv_dim = int(wk.shape[0])
        if "heads" not in cfg or "kv_heads" not in cfg:
            n_head = int(cfg.get("heads") or d // 64)
            cfg.setdefault("heads", n_head)
            cfg.setdefault("kv_heads", max(1, int(round(n_head * kv_dim / max(wq.shape[1], 1)))))
    if "hidden" not in cfg:
        for _k in ("blocks.0.mlp.fc.weight", "blocks.0.mlp.fc1.weight",
                   "blocks.0.mlp.w1.weight", "blocks.0.mlp.up.weight"):
            _t = m.get(_k)
            if _t is not None and _t.dim() == 2:
                cfg["hidden"] = int(_t.shape[0])
                break
    if wpe is None:
        cfg["arch"] = "modern"
    elif not cfg.get("arch"):
        cfg["arch"] = "legacy"
    #: 2026-11-16：1.5B 的 checkpoint 是 **tied** 存的（state_dict 里 head.weight 与
    #: tok_emb.weight 是同一份张量）。只看 meta 会默认 tie=False → 模型变成 1.66B
    #: （多出 151M 的独立 lm_head），与训练时的 1.51B 不是同一个架构。
    if "tie" not in cfg:
        _te, _hd = m.get("tok_emb.weight"), m.get("head.weight")
        if _te is not None and _hd is not None and _te.shape == _hd.shape:
            cfg["tie"] = bool(torch.equal(_te.float(), _hd.float()))
            log(f"tie 由权重推断: {cfg['tie']}")
        else:
            cfg["tie"] = False
    log(f"架构（从权重反推）: {cfg}")
    model = GPT500(
        vocab=int(cfg["vocab"]),
        d=int(cfg["d"]),
        n_layer=int(cfg["layers"]),
        n_head=int(cfg["heads"]),
        n_kv=int(cfg["kv_heads"]),
        hidden=int(cfg["hidden"]),
        max_seq=max(max_seq, 2048),
        modern=str(cfg.get("arch")) == "modern",
        tie=bool(cfg.get("tie", False)),
    )
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    head = ck.get("head")
    #: ⚠️ M500L_base.pt 里 `head` 是一个**字符串**（tied 标记），不是 dict；
    #: 直接 dict 解包会 `'str' object has no attribute 'float'`（2026-10-31 03:10 实测）。
    if isinstance(head, dict):
        sd.update({k: v.float() for k, v in head.items() if torch.is_tensor(v)})
    elif head is not None:
        log(f"head 不是 dict 而是 {type(head).__name__}，按 untied 处理（跳过）")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log(f"装权重：缺失 {len(missing)} · 多余 {len(unexpected)}")
    if missing:
        log(f"  缺失示例 {missing[:4]}")
    return model, cfg


def _parse_mix(mix: str) -> dict:
    """`--mix '{"code*": 3.0, "cot_math": 1.5, "default": 1.0}'` → 归一化成查表用的 dict。

    为什么要有这层：SFT 的「代码份额 ×3」原来靠**复制行**实现（代码版 391,821 行里
    32,890 行是完全重复的对）。2026-11-10 定的是方案 A：数据只留唯一一份，
    份额交给采样权重。支持三种键：
      · 精确 tag 名        `cot_math`
      · 前缀 + `*`         `code*`（匹配 code / code_impl / code_ml / …）
      · `default`          没命中的兜底（默认 1.0）
    """
    if not mix.strip():
        return {}
    raw = json.loads(mix)
    out = {}
    for k, v in raw.items():
        out[str(k)] = float(v)
    return out


def row_weight(tag: str, mix: dict) -> float:
    """一条样本的采样权重：精确名 > 前缀（按最长前缀）> default > 1.0。"""
    if not mix:
        return 1.0
    tag = str(tag or "")
    if tag in mix:
        return max(0.0, mix[tag])
    best = None
    for k in mix:
        if k.endswith("*") and tag.startswith(k[:-1]):
            if best is None or len(k) > len(best):
                best = k
    if best is not None:
        return max(0.0, mix[best])
    return max(0.0, mix.get("default", 1.0))


def make_batches(rows: list[dict], tok, bs: int, seq: int, steps: int, seed: int = 0,
                 mix: dict | None = None, pack: bool = False):
    g = torch.Generator().manual_seed(seed)
    encoded = []
    tags = []
    for r in rows:
        q = tok.encode(str(r["prompt"])).ids
        a = tok.encode(str(r["answer"])).ids + [EOS]
        if len(a) < 2:
            continue
        ids = (q + a)[:seq + 1]
        lab = ([-100] * min(len(q), seq) + a)[:len(ids)]
        if len(ids) < 16:
            continue
        encoded.append((torch.tensor(ids), torch.tensor(lab)))
        tags.append(str(r.get("tag") or ""))
    log(f"可用样本 {len(encoded):,} / {len(rows):,}")

    #: 权重采样：份额不再靠复制行（见 `_parse_mix` 的说明）。
    #: 没有 --mix 时走原来的均匀 randint，逐位不变 —— 老命令行的结果仍可复现。
    w = torch.tensor([row_weight(t, mix or {}) for t in tags], dtype=torch.float64)
    if mix and float(w.sum()) > 0:
        probs = w / w.sum()
        counts = {}
        for t, wi in zip(tags, w.tolist()):
            counts[t] = counts.get(t, 0) + wi
        tot = sum(counts.values())
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:6]
        log("采样权重生效：" + " · ".join(f"{k} {v/tot:.1%}" for k, v in top))
    else:
        probs = None

    #: ── 2026-11-22 新增：打包（packing）──────────────────────────────
    #: 为什么必须加：v8.9/v8.10 的数据答案中位只有 149 字（≈140 token），
    #: 而 seq=1024、batch=8 —— 不打包时每个 step 里**只有 1,100 多个真 token**，
    #: 剩下 86% 全是 pad（loss 被 -100 屏蔽，纯烧算力）。
    #: 后果：v8.9 的 4,831 步只覆盖了 293,522 条里的 38,648 条 = **13% 一遍**，
    #: 模型根本没看全数据 —— 这是「数据改好了分数却不涨」的直接原因之一。
    #: 打包后每个 step 塞满 bs×seq 个真 token，1 遍数据的步数从 ~29,000 降到 ~4,000。
    per = bs * (seq + 1)
    if pack:
        log(f"打包模式：每步 {bs}×{seq} = {per:,} 个位置，全部是真 token（不再 pad）")
        bx, bl = [], []
        have = 0
        for _ in range(steps):
            while have < per:
                if probs is None:
                    i = int(torch.randint(0, len(encoded), (1,), generator=g))
                else:
                    i = int(torch.multinomial(probs, 1, replacement=True, generator=g))
                x, l = encoded[i]
                bx.append(x)
                bl.append(l)
                have += int(x.numel())
            fx, fl = torch.cat(bx), torch.cat(bl)
            cx, cl = fx[:per].view(bs, seq + 1), fl[:per].view(bs, seq + 1)
            rx, rl = fx[per:], fl[per:]
            if rx.numel():
                bx, bl = [rx], [rl]
            else:
                bx, bl = [], []
            have = int(rx.numel())
            #: 打包后一个窗口里横跨多条样本，边界只靠样本自带的 EOS ——
            #: 所以 prompt 段的 label 仍是 -100，答案段照常学。
            yield cx[:, :seq].cuda(), cl[:, 1:seq + 1].cuda()
        return

    for _ in range(steps):
        if probs is None:
            idx = torch.randint(0, len(encoded), (bs,), generator=g)
        else:
            idx = torch.multinomial(probs, bs, replacement=True, generator=g)
        xs, ls = [], []
        for i in idx.tolist():
            x, l = encoded[i]
            pad = seq + 1 - x.numel()
            xs.append(torch.cat([x, torch.zeros(pad, dtype=torch.long)]))
            ls.append(torch.cat([l, torch.full((pad,), -100, dtype=torch.long)]))
        X = torch.stack(xs)[:, :seq].cuda()
        Y = torch.stack(ls)[:, 1:seq + 1].cuda()
        yield X, Y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-last", type=int, default=0, help=">0 时只训最后 N 个 transformer block（+ ln_f），冻结其余参数")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--pack", type=int, default=0,
                    help="1=打包（把多条样本首尾相接塞满 seq，消除 pad 浪费）。"
                         "步数口径随之改变：1 遍 ≈ 总token/(batch×seq)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=100)
    #: 2026-11-18：中途存点（做「评测在训练回路里」的 capability 轨迹用）。
    #: 0 = 只在结束时存；>0 = 每 N 步额外存 <out>.step{N}.pt（model-only，约 6 GB）
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    #: ⭐ 2026-11-10：份额权重。数据只留唯一一份，代码 ×3 这种「量」由这里给，
    #:    不再靠复制行（见 `_parse_mix`）。不给就是原来的均匀采样，逐位不变。
    ap.add_argument("--mix", default="",
                    help='JSON 采样权重，如 \'{"code*": 3.0, "cot_math": 1.5, "default": 1.0}\'')
    args = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tok = Tokenizer.from_file(TOK)

    _raw = pathlib.Path(args.sft).read_text(encoding="utf-8").lstrip()
    try:
        _obj = json.loads(_raw)
        rows = _obj["sft"] if isinstance(_obj, dict) else _obj
    except json.JSONDecodeError:
        #: 2026-11-16：混料脚本写出的是 **jsonl**（一行一条）；整段解析会报 Extra data
        rows = [json.loads(x) for x in _raw.splitlines() if x.strip()]
    #: 2026-11-16：混料脚本写出的是 **jsonl**（一行一条），这里一并支持
        rows = [json.loads(x) for x in _raw.splitlines() if x.strip()]
    log(f"SFT {len(rows):,} 条 · steps {args.steps} · batch {args.batch} · seq {args.seq} · lr {args.lr}")
    model, cfg = build_from_ckpt(pathlib.Path(args.init))
    model = model.cuda()
    if args.train_last > 0:
        n_layer = len(model.blocks)
        for p in model.parameters():
            p.requires_grad = False
        for i in range(max(0, n_layer - args.train_last), n_layer):
            for p in model.blocks[i].parameters():
                p.requires_grad = True
        for p in getattr(model, "ln_f", []).parameters() if hasattr(getattr(model, "ln_f", None), "parameters") else []:
            p.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"只训最后 {args.train_last} 个 block · trainable {trainable:,} / total {sum(p.numel() for p in model.parameters()):,}")
    n_par = sum(p.numel() for p in model.parameters())
    log(f"模型 {n_par:,} 参数 · arch={cfg.get('arch', 'legacy')} d={cfg.get('d')} L={cfg.get('layers')}")

    torch.backends.cuda.matmul.allow_tf32 = True
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.05, fused=True)
    model.train()
    t0 = time.time()
    seen = 0
    for step, (X, Y) in enumerate(make_batches(rows, tok, args.batch, args.seq,
                                               args.steps, seed=args.seed,
                                               mix=_parse_mix(args.mix),
                                               pack=bool(args.pack)), 1):
        lr = args.lr * min(1.0, step / max(args.warmup, 1)) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(X)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   Y.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += int((Y != -100).sum())
        if step % args.log_every == 0 or step == args.steps:
            el = time.time() - t0
            log(f"  step {step}/{args.steps} loss {loss.item():.4f} · lr {lr:.2e} · "
                f"{seen / el:,.0f} 答案token/s · 显存 {torch.cuda.max_memory_allocated() / 1e9:.1f}G")
        #: 中途存点：只给轨迹用，model-only，文件名带 step
        if args.save_every and step % args.save_every == 0 and step != args.steps:
            snap = pathlib.Path(str(args.out) + f".step{step}.pt")
            torch.save({"model": model.state_dict(), "head": None,
                        "meta": {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg,
                                 "tokenizer": "tok65k", "sft_samples": len(rows),
                                 "steps": args.steps, "step": step, "lr": args.lr, "seq": args.seq}},
                       snap)
            log(f"  [轨迹] 存点 {snap.name}（{snap.stat().st_size / 1e9:.2f} GB）")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg, "tokenizer": "tok65k",
            "sft_samples": len(rows), "steps": args.steps, "lr": args.lr, "seq": args.seq,
            "posttrain": {"eos_id": EOS, "sft_samples": len(rows), "steps": args.steps,
                          "lr": args.lr, "seq": args.seq}}
    torch.save({"model": model.state_dict(), "head": None, "meta": meta}, out)
    log(f"已存 {out}（{out.stat().st_size / 1e9:.2f} GB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
