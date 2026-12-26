# -*- coding: utf-8 -*-
"""推测解码：用「截断层数的自己」当 draft（2026-11-11）

为什么这么做：DeepSeek 把推测解码列为 DeepInfer 的核心特性。我们手上有 1.5B 的 checkpoint，
但没有同词表的 draft 模型 —— 所以直接**截断前 N 层**当 draft（同词表、零额外训练）。

原理（greedy 版）：draft 连出 k 个 token，target 用一次前向验这 k 个，
按「从第 0 个开始逐个比对 target 的 argmax」接受前缀；第一个不一致处用 target 的预测纠正。
全部接受时再白拿一个 target token。

⚠️ 下标极易写错（第一版就错在这里：接受率 0% 且输出乱码）：
   prefill 的最后一个 logits 预测 props[0]；
   而喂入 props 之后，out[i] 预测的是 props[i+1]。
   所以 pred[0] 来自 prefill，pred[i>0] 来自 out[i-1]。
"""
from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, "<HOME>/repo")
from research.pretrain500 import GPT500                    # noqa: E402

STRIP = ("module.", "_orig_mod.")


def _strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def load_ckpt(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = {_strip(k): v for k, v in ck["model"].items()}
    return ck["arch"], ck["vocab"], sd, int(ck.get("step", -1))


def build_draft(arch, vocab, sd, n_layers: int):
    """用 target 的前 n_layers 层 + 同一个 embedding/head 造 draft。"""
    darch = dict(arch)
    darch["n_layer"] = n_layers
    draft = GPT500(vocab=vocab, modern=arch.get("modern", True), tie=True, **darch)
    new = {}
    for k, v in sd.items():
        if k.startswith("blocks.") and int(k.split(".")[1]) >= n_layers:
            continue
        new[k] = v
    draft.load_state_dict(new, strict=True)
    draft.eval()
    return draft, darch


def _trim(past, n_keep):
    """把每层 KV cache 截到前 n_keep 个位置（k/v 形状 [B, H, T, D]）。"""
    if past is None:
        return None
    return [(k[:, :, :n_keep, :].contiguous(), v[:, :, :n_keep, :].contiguous())
            for k, v in past]


@torch.no_grad()
def greedy(target, ids, n_new, device):
    t0 = time.time()
    logits, past = target(torch.tensor([ids], device=device), None, True)
    out = []
    for _ in range(n_new):
        tok = int(torch.argmax(logits[0, -1]).item())
        out.append(tok)
        logits, past = target(torch.tensor([[tok]], device=device), past, True)
    return out, time.time() - t0


@torch.no_grad()
def spec(target, draft, ids, n_new, k=4, device="cuda"):
    """推测解码（greedy 校验）。返回 (ids, 秒, 接受率, 提案数, target 前向次数)。"""
    t0 = time.time()
    L = len(ids)
    logits_t, past_t = target(torch.tensor([ids], device=device), None, True)
    logits_d, past_d = draft(torch.tensor([ids], device=device), None, True)
    out = []
    n_prop = n_acc = n_fwd = 0

    while len(out) < n_new:
        kk = min(k, n_new - len(out))
        #: ① draft 连出 kk 个
        props, d_logits, d_past = [], logits_d, past_d
        for _ in range(kk):
            tok = int(torch.argmax(d_logits[0, -1]).item())
            props.append(tok)
            d_logits, d_past = draft(torch.tensor([[tok]], device=device), d_past, True)
        #: ② target 一次验
        t_logits, v_past = target(torch.tensor([props], device=device), past_t, True)
        n_fwd += 1
        preds = [int(torch.argmax(logits_t[0, -1]).item())]
        for i in range(kk):
            preds.append(int(torch.argmax(t_logits[0, i]).item()))

        m = 0
        while m < kk and preds[m] == props[m]:
            m += 1
        n_prop += kk
        n_acc += m

        if m == kk:
            out.extend(props)
            if len(out) < n_new:
                bonus = preds[kk]
                out.append(bonus)
                #: v_past 覆盖到 L+kk-1 的位置；bonus 是第 L+kk 个 token
                logits_t, past_t = target(torch.tensor([[bonus]], device=device), v_past, True)
                logits_d, past_d = draft(torch.tensor([[bonus]], device=device),
                                         _trim(d_past, L + kk), True)
            else:
                logits_t, past_t = t_logits[:, -1:], v_past
                logits_d, past_d = d_logits, d_past
        else:
            fix = preds[m]
            out.extend(props[:m])
            if len(out) < n_new:
                out.append(fix)
                base = L + m                     #: 把 cache 截到纠正位置之前
                logits_t, past_t = target(torch.tensor([[fix]], device=device),
                                          _trim(v_past, base), True)
                logits_d, past_d = draft(torch.tensor([[fix]], device=device),
                                         _trim(d_past, base), True)
            else:
                logits_t, past_t = t_logits[:, :1], v_past
                logits_d, past_d = d_logits, d_past
        L = len(ids) + len(out)
        out = out[:n_new]
    return out, time.time() - t0, n_acc / max(1, n_prop), n_prop, n_fwd
