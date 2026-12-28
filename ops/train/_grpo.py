#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GRPO（无 critic，组内优势 + 规则奖励 + KL）—— 按 2026-11-19 方案落地（P2）。

启动：
  python ops/train/_grpo.py --init <CKPT_DIR>/ckpt_sft_v6.pt \
      --pool .cache/rl_pool_v0.jsonl --out <CKPT_DIR>/ckpt_grpo_v6.pt \
      --steps 600 --prompts 8 --group 8 --max-new 320 --lr 1e-6 --kl 0.001

要点：
  · 每个 prompt 采 G 条（温度采样）；reward 由 `_rl_reward.score_answer` 给；
  · advantage = (r - 组内均值) / 组内标准差；组内全同则跳过（无梯度）；
  · loss = -min(ratio*A, clip(ratio)*A) + beta*KL(k3)，KL 对参考模型（冻结）；
  · 用 `ops/eval/_eval610.py` 的 `build` 读 ckpt，避免维护第二套架构代码。
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
EOS = 1


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(REPO / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build_models(init: str, ref_init: str, device: str):
    ev = _load("ev610", "ops/eval/_eval610.py")
    policy = ev.build(init).to(device)
    policy.train()
    ref = ev.build(ref_init).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return policy, ref, ev


@torch.no_grad()
def sample_group(model, tok, prompt: str, group: int, max_new: int,
                 temp: float = 0.9, top_p: float = 0.95, device: str = "cuda",
                 eos: int = EOS):
    """同一 prompt 一次采 group 条（batch=group 并行解码，KV cache）。"""
    ids = tok.encode(prompt).ids
    if len(ids) > 3600:
        ids = ids[-3600:]
    x = torch.tensor([ids] * group, dtype=torch.long, device=device)
    past = None
    outs = [[] for _ in range(group)]
    done = [False] * group
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x
        o = model(cur, past, use_cache=True)
        logits, past = o if isinstance(o, tuple) and len(o) == 2 else (o, None)
        nt = logits[:, -1, :].float() / max(temp, 1e-6)
        probs = torch.softmax(nt, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        keep = torch.cumsum(sp, dim=-1) <= top_p
        keep[:, 0] = True
        mask = torch.zeros_like(keep)
        mask.scatter_(1, si, keep)
        probs = probs * mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        nxt = torch.multinomial(probs, 1).squeeze(1)
        for i in range(group):
            if done[i]:
                nxt[i] = eos
            else:
                outs[i].append(int(nxt[i]))
                if int(nxt[i]) == eos:
                    done[i] = True
        if all(done):
            break
        x = nxt.view(group, 1)
    res = []
    for gen in outs:
        body = gen[:-1] if gen and gen[-1] == eos else gen
        res.append((tok.decode(body).strip(), list(gen)))
    return res


def batch_logp(model, prompt_ids: list[int], gen_ids_list: list[list[int]], device: str):
    """一次前向算一组 completion 的 logprob（只取 completion 位置），返回 (logp, seq_idx)。"""
    seqs, maxlen = [], 0
    for gen in gen_ids_list:
        full = prompt_ids + gen
        seqs.append(full)
        maxlen = max(maxlen, len(full))
    B = len(seqs)
    ids = torch.zeros(B, maxlen, dtype=torch.long, device=device)
    labels = torch.full((B, maxlen), -100, dtype=torch.long, device=device)
    for i, full in enumerate(seqs):
        L = len(full)
        ids[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        labels[i, len(prompt_ids):L] = torch.tensor(full[len(prompt_ids):], dtype=torch.long, device=device)
    #: 因果 LM 对齐：logits[t] 预测 ids[t+1] ⇒ X=ids[:-1], Y=labels[1:]
    logits = model(ids[:, :-1])
    Y = labels[:, 1:]
    mask = Y != -100
    sel = logits[mask].float()
    lbl = Y[mask]
    logp = torch.log_softmax(sel, dim=-1).gather(-1, lbl.unsqueeze(-1)).squeeze(-1)
    seq_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, maxlen - 1)[mask]
    return logp, seq_idx


def grpo_loss(logp_cur, logp_old, logp_ref, adv_token, seq_idx, clip: float = 0.2,
              beta: float = 0.001):
    """逐序列平均的 clipped 目标 + k3 KL。"""
    ratio = torch.exp(logp_cur - logp_old)
    surr = torch.min(ratio * adv_token,
                     torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_token)
    dkl = logp_ref - logp_cur
    kl = torch.exp(dkl) - dkl - 1.0
    per_token = -surr + beta * kl
    n_seq = int(seq_idx.max().item()) + 1 if seq_idx.numel() else 0
    sums = torch.zeros(n_seq, device=logp_cur.device, dtype=per_token.dtype)
    cnts = torch.zeros(n_seq, device=logp_cur.device, dtype=per_token.dtype)
    sums.index_add_(0, seq_idx, per_token)
    cnts.index_add_(0, seq_idx, torch.ones_like(per_token))
    seq_loss = sums / cnts.clamp(min=1.0)
    return seq_loss.mean()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--ref", default="", help="参考模型 ckpt（默认同 --init）")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="<CKPT_DIR>/tokenizer65k/tokenizer.json")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--prompts", type=int, default=8, help="每步 prompt 数")
    ap.add_argument("--group", type=int, default=8, help="每 prompt 采样条数 G")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--kl", type=float, default=0.001)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-prompt-len", type=int, default=1600)
    ap.add_argument("--reward-module", default="ops/train/_rl_reward.py",
                    help="规则奖励模块（相对仓库根；默认沿用 _rl_reward.py；V36 逻辑 RLVR 用 ops/train/_rl_reward_logic.py）")
    ap.add_argument("--prompt-template", default="问：{q}\n答：",
                    help="prompt 模板，{q} 为 item['q']；默认 f\"问：{q}\\n答：\"")
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="batch_logp/反传按序列分块数；0=不分块（向后兼容）。"
                         "长 prompt（SynLogic/Enigmata 可达 2k+ token）×G=8 时建议 2 防 OOM")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    rl = _load("rl_reward", a.reward_module)
    torch.manual_seed(a.seed)
    tok = Tokenizer.from_file(a.tok)
    rows = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit("pool 为空")
    print(f"RL pool {len(rows)} 题 · steps {a.steps} · G {a.group} · prompts/step {a.prompts}", flush=True)
    policy, ref, ev = build_models(a.init, a.ref or a.init, a.device)
    # Preserve the text architecture in GRPO checkpoints so the standard
    # evaluator can reconstruct the model without guessing n_head from shapes
    # (the fallback wq.shape[0] // 64 is wrong for d=2304, heads=16).
    _init_ck = torch.load(a.init, map_location="cpu", weights_only=False, mmap=True)
    _arch_cfg = (_init_ck.get("meta") or {}).get("arch_cfg")
    del _init_ck
    use_cuda = str(a.device).startswith("cuda")
    ac_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_cuda else contextlib.nullcontext
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.0, fused=use_cuda)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    idx = 0
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / max(a.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot_r, n_used, n_skip = 0.0, 0, 0
        losses = []
        for _ in range(a.prompts):
            item = rows[idx % len(rows)]
            idx += 1
            prompt = a.prompt_template.format(q=item.get("q") or item.get("prompt") or "")
            if len(tok.encode(prompt).ids) > a.max_prompt_len:
                n_skip += 1
                continue
            with torch.no_grad(), ac_ctx():
                res = sample_group(policy, tok, prompt, a.group, a.max_new, a.temp, a.top_p, a.device)
            texts = [t for t, _ in res]
            gens = [g for _, g in res]
            scs = [rl.score_answer(item, t, n_tokens=len(g)) for t, g in zip(texts, gens)]
            rew = torch.tensor([s["reward"] for s in scs], dtype=torch.float32, device=a.device)
            tot_r += float(rew.mean())
            if a.group > 1:
                adv = (rew - rew.mean()) / (rew.std(unbiased=False) + 1e-4)
            else:
                adv = torch.zeros_like(rew)
            if float(adv.abs().max()) < 1e-6:
                n_skip += 1
                continue
            valid = [(i, g) for i, g in enumerate(gens) if g]
            if not valid:
                n_skip += 1
                continue
            pids = tok.encode(prompt).ids
            sgens = [g for _, g in valid]
            sadv = adv[torch.tensor([i for i, _ in valid], device=a.device)]
            #: 2026-12-29：长 prompt × G 条序列整批做带梯度前向会 OOM（V36 池真实 prompt
            #  p95≈1.5k token，8×256 实测 72G+）。--micro-batch>0 时按序列分块累计梯度，
            #  各序列平均损失的加权和与不分块一致；0 时保持原行为。
            mb = a.micro_batch if a.micro_batch and a.micro_batch > 0 else len(sgens)
            loss = 0.0
            n_valid = len(sgens)
            for c0 in range(0, n_valid, mb):
                idxs = list(range(c0, min(c0 + mb, n_valid)))
                cgens = [sgens[j] for j in idxs]
                cadv = sadv[torch.tensor(idxs, device=a.device)]
                with torch.no_grad(), ac_ctx():
                    old_lp, sid = batch_logp(policy, pids, cgens, a.device)
                    ref_lp, _ = batch_logp(ref, pids, cgens, a.device)
                with ac_ctx():
                    cur_lp, _ = batch_logp(policy, pids, cgens, a.device)
                    closs = grpo_loss(cur_lp, old_lp, ref_lp, cadv[sid], sid, a.clip, a.kl)
                (closs * (len(idxs) / n_valid) / max(1, a.prompts)).backward()
                loss += float(closs.item()) * len(idxs) / n_valid
            losses.append(loss)
            n_used += 1
        opt.step()
        if step % a.log_every == 0 or step == a.steps:
            el = time.time() - t0
            ml = sum(losses) / max(len(losses), 1)
            mem = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
            print(f"  step {step}/{a.steps} · loss {ml:.4f} · reward {tot_r / max(a.prompts, 1):.3f} "
                  f"· used {n_used}/{a.prompts} · lr {lr:.2e} · {el / max(step, 1):.1f}s/步 "
                  f"· 显存 {mem:.1f}G", flush=True)
        if a.save_every and step % a.save_every == 0 and step != a.steps:
            snap = pathlib.Path(f"{a.out}.step{step}.pt")
            torch.save({"model": policy.state_dict(), "head": None,
                        "meta": {"grpo": {"steps": a.steps, "step": step, "lr": a.lr,
                                          "group": a.group, "kl": a.kl, "pool": a.pool,
                                          "reward_module": a.reward_module,
                                          "prompt_template": a.prompt_template,
                                          "micro_batch": a.micro_batch},
                                  "arch_cfg": _arch_cfg}}, snap)
            print(f"  [轨迹] 存点 {snap.name}", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "head": None,
                "meta": {"grpo": {"steps": a.steps, "lr": a.lr, "group": a.group,
                                  "kl": a.kl, "pool": a.pool, "prompts": a.prompts,
                                  "reward_module": a.reward_module,
                                  "prompt_template": a.prompt_template,
                                  "micro_batch": a.micro_batch},
                          "arch_cfg": _arch_cfg}}, out)
    print(f"已存 {out}（{out.stat().st_size / 1e9:.2f} GB）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
