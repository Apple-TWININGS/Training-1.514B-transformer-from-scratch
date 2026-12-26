# -*- coding: utf-8 -*-
"""prompt-lookup 推测解码（2026-11-11）

为什么不用 draft 模型：实测层截断 draft 的接受率只有 4–10%（见
`docs/serving/推测解码-层截断失败记录.md`）。而 **prompt-lookup 不需要任何额外模型**：

    用「当前已生成序列的最后 n 个 token」去**前面的上下文里找同样的 n-gram**，
    把那次出现之后的几个 token 当作提案，交给 target 一次前向验证。

RAG / 合同抽取 / 制度问答这类「答案大量抄上下文」的场景，接受率能到 50–80%。

与 draft 版的关键区别：**没有 draft 模型，也就没有 draft cache 需要回滚** ——
提案直接从文本里取，验证循环只维护 target 的 KV cache，逻辑简单得多。
"""
from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, "<HOME>/repo")
from ops.chat.spec_decode import _trim                       # noqa: E402


def lookup(tokens, max_k=4, min_ngram=3, max_ngram=12):
    """在 tokens 里找「与结尾相同的最长 n-gram」，返回它后面的 max_k 个 token。"""
    n = len(tokens)
    if n < min_ngram + 1:
        return []
    upper = min(max_ngram, n - 1)
    for g in range(upper, min_ngram - 1, -1):
        tail = tokens[n - g:]
        #: 从后往前找最近的一次出现（越近越可能语义连贯）
        for start in range(n - g - 1, -1, -1):
            if tokens[start:start + g] == tail:
                nxt = tokens[start + g:start + g + max_k]
                if nxt:
                    return list(nxt)
    return []


@torch.no_grad()
def spec_lookup(target, ids, n_new, k=4, device="cuda", min_ngram=3):
    """返回 (ids, 秒, 接受率, 提案数, target 前向次数)。"""
    t0 = time.time()
    L = len(ids)
    logits, past = target(torch.tensor([ids], device=device), None, True)
    all_ids = list(ids)
    out = []
    n_prop = n_acc = n_fwd = 0

    while len(out) < n_new:
        kk = min(k, n_new - len(out))
        props = lookup(all_ids, max_k=kk, min_ngram=min_ngram)
        if not props:
            #: 找不到可抄的 n-gram → 退回逐 token（与基线同速）
            tok = int(torch.argmax(logits[0, -1]).item())
            out.append(tok)
            all_ids.append(tok)
            logits, past = target(torch.tensor([[tok]], device=device), past, True)
            continue

        props = props[:kk]
        t_logits, v_past = target(torch.tensor([props], device=device), past, True)
        n_fwd += 1
        preds = [int(torch.argmax(logits[0, -1]).item())]
        for i in range(len(props)):
            preds.append(int(torch.argmax(t_logits[0, i]).item()))

        m = 0
        while m < len(props) and preds[m] == props[m]:
            m += 1
        n_prop += len(props)
        n_acc += m

        if m == len(props):
            out.extend(props)
            all_ids.extend(props)
            if len(out) < n_new:
                bonus = preds[len(props)]
                out.append(bonus)
                all_ids.append(bonus)
                logits, past = target(torch.tensor([[bonus]], device=device), v_past, True)
            else:
                logits, past = t_logits[:, -1:], v_past
        else:
            fix = preds[m]
            out.extend(props[:m])
            all_ids.extend(props[:m])
            if len(out) < n_new:
                out.append(fix)
                all_ids.append(fix)
                base = L + len(out) - 1
                logits, past = target(torch.tensor([[fix]], device=device),
                                      _trim(v_past, base), True)
            else:
                logits, past = t_logits[:, :1], v_past
        out = out[:n_new]
        all_ids = all_ids[:len(ids) + len(out)]
    return out, time.time() - t0, n_acc / max(1, n_prop), n_prop, n_fwd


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
