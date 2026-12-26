#!/usr/bin/env python
"""500M **预训练**（从零）—— 现代架构 vs 现状架构，两条臂，同一份 10B 语料。

# 这个文件要解决的问题

仓库里现有的 `research/runner.py` + `mini_transformer.py` 是**上一代**模型：
learned `wpe`（硬顶 1024，**不能外推**）、untied `lm_head`（白扔 9% 参数）、
AdamW、没有 RoPE/RMSNorm/SwiGLU。500M 这一轮要的就是把这些换掉，
所以模型与训练器都在这里重写一份，**不改老路径**（老路径还背着 10 条 XL 臂的历史）。

# 两条臂（事前登记，`_补语料计划.md` §5）

| 臂 | 架构 | 优化器 |
|---|---|---|
| **A1 现代** | **RoPE** + **tied embedding** + **RMSNorm** + **SwiGLU** + **QK-norm** + GQA | **Muon**（矩阵）+ AdamW（其余） |
| **A2 现状** | learned `wpe` + untied + LayerNorm + GELU | 纯 AdamW |

⚠️ **这两条臂同时换了架构和优化器**，所以「现代组件值多少分」这件事
**只得到合并效应**，拆不开。这是 `_补语料计划.md` 里自觉接受的混淆项
（预算只够 2 臂）。要拆的话是 4 臂 × ¥370，没批。

# 参数对齐（很重要，否则比的是「谁大」）

    A1: d=1280 · L=24 · heads=16 · kv_heads=4 · SwiGLU h=3456 · tied   ⇒ ≈ **500.8M**
    A2: d=1280 · L=26 · heads=16 · GELU h=3456 · untied + wpe          ⇒ ≈ **505.8M**

差 1%（GELU 每层参数少 4.4M，所以多两层补回来）。两边 token 数、序列长、
batch 完全一样 ⇒ 按 6ND 估的算力差 <1%，**不是「谁大谁赢」**。

# 学习率为什么是这两个数

`Muon 0.02` + `AdamW 3e-4` 取自 nanochat / modded-nanogpt 那一档的常用值。
**我们没有余量做 LR 扫描**（一次 ¥370 / 33 小时），所以这是单点取值 ——
自觉接受的风险，写在 `_500M_架构与训练方案.md` 里，不许事后说成「调过的」。

用法：
    python -m research.pretrain500 --arch modern --opt muon --smoke
    python -m research.pretrain500 --arch modern --opt muon --tokens 10e9 --tag a1muon
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────────────────
# 模型
# ─────────────────────────────────────────────────────────────────────────────


class RMSNorm(nn.Module):
    """无均值、无偏置的归一化（现代标准件）。

    为什么换掉 LayerNorm：省一次均值归约和一组 bias，在 500M 这个量级上
    约等于**白拿** 0.5–1% 的吞吐，且实测不比 LayerNorm 差。

    ⚠️ **必须用 `F.rms_norm` 这个融合实现**。第一版我自己写成
    `x.float() → 乘 rsqrt(mean(x²)) → 再乘 weight`，跑出来 A1 只有
    **22.3k tok/s**（A2 35.3k）。原因不是 FLOP 而是**带宽**：
    每次调用都把 `[B, H, T, D]` 的 q/k 升一遍 fp32（84 MB → 168 MB），
    24 层 × 每层 2 次，全是纯搬运。换成融合算子之后省掉全部中间张量。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        #: ⚠️ **权重必须转成输入的 dtype**，否则融合内核不生效：
        #:     `UserWarning: Mismatch dtype between input and weight: input dtype =
        #:      c10::BFloat16, weight dtype = float, Cannot dispatch to fused implementation`
        #:    —— 这条警告在第一次起跑时就出现了（A1 只有 19.3k tok/s），
        #:    说明我上一版「换成 `F.rms_norm` 就快了」的判断**只对了一半**：
        #:    算子换了，但参数是 fp32、autocast 下输入是 bf16，内核直接退回非融合路径。
        #:    代价：每次调用多一次 `[D]` 的 dtype 转换（D=1280 或 80，几 KB），
        #:    相对「整块激活 fp32 搬运」可以忽略；梯度照旧回传到 fp32 的那份权重。
        return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)


class LayerNorm(nn.Module):
    """A2 腿要的**老式** LayerNorm（带 bias、减均值）—— 对照臂不能偷偷也用新件。"""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, (x.size(-1),), self.weight, self.bias, self.eps)


def build_rope(head_dim: int, max_seq: int, theta: float = 10000.0):
    """预计算 RoPE 的 cos/sin 表（`[max_seq, head_dim]`，float32）。"""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(t, inv)                      # [T, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)          # [T, head_dim]
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin, start_pos: int = 0):
    """`q/k`: `[B, H, T, D]`；`cos/sin`: `[T, D]`。

    `start_pos` 是**增量解码**用的偏移：带 KV cache 时每一步只算一个新 token，
    它的绝对位置不是 0，而是 cache 里已有的长度。
    """
    T = q.size(-2)
    c = cos[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
    s = sin[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


class Attention(nn.Module):
    """GQA + SDPA（A800 上会走 flash 后端）+ 可选 QK-norm。

    QK-norm 只在现代腿开：它是**很便宜的一味稳定剂**（每个 head 两个 d 维向量），
    代价可以忽略，而 bf16 下大 lr 时它能救一整轮。
    """

    def __init__(self, d: int, n_head: int, n_kv: int, modern: bool):
        super().__init__()
        self.n_head, self.n_kv = n_head, n_kv
        self.d_head = d // n_head
        self.modern = modern
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv * self.d_head, bias=False)
        self.wv = nn.Linear(d, n_kv * self.d_head, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        if modern:
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)

    def forward(self, x, cos, sin, attn_mask=None):
        #: 训练 / 评估走这条：不建 cache，`is_causal=True` 与改动前逐位一致。
        o, _ = self.forward_cached(x, cos, sin, attn_mask=attn_mask)
        return o

    def forward_cached(self, x, cos, sin, past_kv=None, start_pos: int = 0, attn_mask=None):
        """增量前向：返回 `(输出, (k, v))`，`k/v` 已加过 RoPE、已拼上历史。

        - `past_kv is None`：整段 prefill，`is_causal=True`，与 `forward()` 同一路径；
        - 带 cache：只算新 token，**必须给显式掩码** —— `is_causal` 在
          `q_len != k_len` 时按左上角对齐，偏移过的 cache 会算错。
        """
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        if self.modern:
            q, k = self.q_norm(q), self.k_norm(k)
            q, k = apply_rope(q, k, cos, sin, start_pos)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        #: ⚠️ GQA **不手工 `repeat_interleave`**：`enable_gqa=True` 让内核按
        #:    头数比索引，数值一样、少一次复制（flash 的 GQA 分支也才走得到）。
        gqa = self.n_kv != self.n_head
        if attn_mask is not None:
            #: Packed-document training uses a block-diagonal causal mask [B,1,T,T].
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=gqa)
        elif T == 1:
            #: 单 token：所有 key 都可见，不要 mask。
            o = F.scaled_dot_product_attention(q, k, v, enable_gqa=gqa)
        elif past_kv is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
        else:
            k_len = k.size(2)
            rows = torch.arange(k_len, device=q.device)[None, :]
            cols = (start_pos + torch.arange(T, device=q.device))[:, None]
            mask = torch.where(rows <= cols, 0.0, float("-inf")).to(q.dtype)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        o = o.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(o), (k, v)


class MLP(nn.Module):
    """SwiGLU（现代）或 GELU（对照）—— 对照腿必须用老的那套。"""

    def __init__(self, d: int, hidden: int, modern: bool):
        super().__init__()
        self.modern = modern
        if modern:
            self.w1 = nn.Linear(d, hidden, bias=False)
            self.w3 = nn.Linear(d, hidden, bias=False)
            self.w2 = nn.Linear(hidden, d, bias=False)
        else:
            self.fc = nn.Linear(d, hidden, bias=False)
            self.proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        if self.modern:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d: int, n_head: int, n_kv: int, hidden: int, modern: bool):
        super().__init__()
        self.ln1 = RMSNorm(d) if modern else LayerNorm(d)
        self.attn = Attention(d, n_head, n_kv, modern)
        self.ln2 = RMSNorm(d) if modern else LayerNorm(d)
        self.mlp = MLP(d, hidden, modern)

    def forward(self, x, cos, sin, attn_mask=None):
        x = x + self.attn(self.ln1(x), cos, sin, attn_mask=attn_mask)
        return x + self.mlp(self.ln2(x))

    def forward_cached(self, x, cos, sin, past_kv=None, start_pos: int = 0, attn_mask=None):
        """与 `forward` 同一套运算，只是把 attn 的 `(k, v)` 交出去给下一步复用。"""
        o, kv = self.attn.forward_cached(self.ln1(x), cos, sin, past_kv, start_pos, attn_mask=attn_mask)
        x = x + o
        return x + self.mlp(self.ln2(x)), kv


class GPT500(nn.Module):
    def __init__(self, vocab: int, d: int, n_layer: int, n_head: int, n_kv: int,
                 hidden: int, max_seq: int, modern: bool, tie: bool,
                 rope_theta: float = 10000.0):
        super().__init__()
        assert d % n_head == 0
        self.modern, self.tie = modern, tie
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab, d)
        if modern:
            #: RoPE 不是参数，注册成 buffer（`.pt` 里会存，但 load 时按形状对齐）
            cos, sin = build_rope(d // n_head, max_seq, rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            #: 对照腿：learned 位置嵌入，**硬顶 max_seq**（这就是要淘汰的那道墙）
            self.wpe = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList(
            [Block(d, n_head, n_kv, hidden, modern) for _ in range(n_layer)])
        self.ln_f = RMSNorm(d) if modern else LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        #: 激活检查点开关：1B 档单卡跑 2048–4096 序列时，激活能吃满 80 GB，
        #: 打开后只存每块输入、反向时重算前向（时间 +30% 左右，显存降一大截）。
        self.grad_ckpt = False
        if tie:
            self.head.weight = self.tok_emb.weight      # 共享权重（省 83.9M 参数）
        self.apply(self._init)
        #: 残差输出投影按 1/sqrt(2L) 缩放（GPT-2 那套），深层稳定性的半分钱便宜
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight") or \
               name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, past=None, use_cache: bool = False, inputs_embeds=None, attn_mask=None):
        """前向。默认行为与改动前**完全一致**（只吃 `idx`，返回 logits）。

        `past` / `use_cache` 是给**增量解码**用的（2026-10-29 加）：

        - `past`: 每层一个 `(k, v)`，来自上一次调用返回的第二个值；
          `None` 表示这是 prefill（整段题面）。
        - `use_cache=True` 时返回 `(logits, new_past)`，否则只返回 `logits`。

        原来没有 cache 时，生成每个 token 都要把整段重算一遍（`O(T²)`）；
        加上之后每步只算一个新 token（`O(T)`），CPU 上差距随长度线性拉大。
        训练 / 评估路径不受影响：不传参数就走回下面那条老分支。
        """
        #: 视觉接口（2026-11-11）：`inputs_embeds` 不为 None 时直接用它当输入序列
        #: （图像 patch 投影后的向量拼在前面），`idx` 只用于占位。默认 None，老路径不变。
        if inputs_embeds is not None:
            x_in = inputs_embeds
            B, T = x_in.shape[0], x_in.shape[1]
        else:
            x_in = None
            B, T = idx.shape
        if T > self.max_seq:
            raise ValueError(f"序列 {T} 超过 max_seq {self.max_seq}")
        start_pos = int(past[0][0].size(-2)) if past is not None else 0
        if start_pos + T > self.max_seq:
            raise ValueError(f"序列 {start_pos + T} 超过 max_seq {self.max_seq}")
        x = self.tok_emb(idx) if x_in is None else x_in
        if self.modern:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            pos = torch.arange(start_pos, start_pos + T, device=idx.device)
            x = x + self.wpe(pos)
            cos = sin = None
        if self.grad_ckpt and self.training:
            if use_cache:
                raise RuntimeError("grad_ckpt 与 use_cache 不能同时开（训练用不到 cache）")
            for b in self.blocks:
                #: use_reentrant=False 才能和 AMP/参数共享一起正常工作
                x = torch.utils.checkpoint.checkpoint(b, x, cos, sin, attn_mask, use_reentrant=False)
            return self.head(self.ln_f(x))
        new_past = [] if use_cache else None
        for i, b in enumerate(self.blocks):
            if use_cache or past is not None:
                pkv = past[i] if past is not None else None
                x, kv = b.forward_cached(x, cos, sin, pkv, start_pos, attn_mask=attn_mask)
                if use_cache:
                    new_past.append(kv)
            else:
                x = b(x, cos, sin, attn_mask=attn_mask)
        logits = self.head(self.ln_f(x))
        return (logits, new_past) if use_cache else logits

    def n_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel() + (0 if self.tie else self.head.weight.numel())
        return total, total - emb

    def param_groups(self):
        """按 Muon 的规矩切：**2 维且不是 embedding/head** 的走 Muon，其余走 AdamW。

        这条切法不是随手写的：Muon 的正交化对**矩阵**有效，
        对 embedding（本质是查表）和 1 维的 norm/scale 没有意义 ——
        把 embedding 塞进 Muon 会把它变成一堆正交化的随机行，训练直接崩。
        """
        muon, adamw = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_emb = ("tok_emb" in name) or (name == "head.weight")
            if p.ndim == 2 and not is_emb:
                muon.append((name, p))
            else:
                adamw.append((name, p))
        return muon, adamw


class Cached500:
    """把 `GPT500` 接到聊天页那条**老接口**上，并且真的吃 KV cache。

    页面里生成循环（`ops/chat/webchat.py`、`ops/serve/webchat_worker.py`）写的是老
    `GPT` 的调用约定::

        logits, past = model(cur, past)      # 第一次 past=None，之后每次一个 token

    而 `GPT500.forward` 是 `forward(idx, past=None, use_cache=False)`：不传
    `use_cache` 只返回 logits（训练/评估路径保持原样），传了才返回
    `(logits, new_past)`。两边约定不同，中间要有一层接线。

    ⚠️ 2026-10-29 之前这里是 `return self._m(x), None` —— 把 `past` 直接丢掉。
    功能上看不出来（页面照常出字），但每个 token 都把整段重算一遍，是 **O(T²)**：
    同一份权重、同一批 token，接上 cache 后 CPU 上 1103 → 364 ms/token（3.04×，
    见 `ops/eval/_kvcache_verify.py`）。

    **不动权重**：KV cache 只改前向怎么算，不改任何参数 —— `state_dict()` 前后逐键
    相同，老 `.pt` 直接 `load_state_dict` 就能吃上加速，不需要重训或转换。
    """

    def __init__(self, model):
        self._m = model

    # -- 老接口 ---------------------------------------------------------
    def _run(self, x, past=None):
        return self._m(x, past=past, use_cache=True)

    def __call__(self, x, past=None, **_kw):
        return self._run(x, past)

    def forward(self, x, past=None, **_kw):
        return self._run(x, past)

    # -- 透传 -----------------------------------------------------------
    def eval(self):
        return self._m.eval()

    def train(self, mode: bool = True):
        return self._m.train(mode)

    def __getattr__(self, name: str):
        #: 只有常规查找失败才会走到这里 ⇒ 不会遮挡 `_m` 本身（它在实例字典里）。
        return getattr(self._m, name)

    def __repr__(self) -> str:  # pragma: no cover - 只为日志好读
        return f"Cached500({self._m!r})"


def wrap_cached(model):
    """给一个 `GPT500` 套上带 cache 的老接口；已经套过就原样返回（幂等）。"""
    if isinstance(model, Cached500):
        return model
    return Cached500(model)


# ─────────────────────────────────────────────────────────────────────────────
# Muon（矩阵参数）—— 照 modded-nanogpt / nanochat 的那套实现
# ─────────────────────────────────────────────────────────────────────────────


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7):
    """把梯度矩阵**正交化**（近似 `U V^T`），这是 Muon 与 AdamW 的本质差别。

    用 Newton–Schulz 迭代而不是 SVD：SVD 在 fp32 上做一次要几百毫秒，
    而 NS5 是 5 次矩阵乘，A800 上几十微秒 —— 这才是 Muon 能用的原因。
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """对 2 维参数做「动量 + 正交化」更新；1 维参数不该进这里（见 `param_groups`）。"""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(grad)
                buf = st["buf"]
                buf.mul_(g["momentum"]).add_(grad)
                upd = grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                upd = zeropower_via_newtonschulz5(upd, g["ns_steps"])
                #: 形状缩放：Muon 的更新是「正交矩阵」，量纲与形状无关，
                #: 不做这一步的话宽矩阵和窄矩阵会拿到差很多的有效步长。
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd, alpha=-g["lr"] * scale)


# ─────────────────────────────────────────────────────────────────────────────
# 数据：uint16 分片 + 按 7:2:1 采
# ─────────────────────────────────────────────────────────────────────────────


class Shards:
    """读 `corpus-65k/manifest.json` 与各 profile 的 uint16 分片。

    为什么**不整份读进内存**：10B token × 2 B = 20 GB。这台机器有 1 TB 内存，
    读得下，但读一次要几十秒、且换臂要再来一遍。memmap 让两臂共用同一份页缓存，
    第二臂几乎零成本。
    """

    def __init__(self, root: str | pathlib.Path, mix: str = ""):
        root = pathlib.Path(root)
        self.man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.eos = int(self.man["eos"])
        self.vocab = int(self.man["vocab_size"])
        self.profiles: dict[str, list[np.ndarray]] = {}
        self.weights: dict[str, float] = {}
        tot = 0
        for prof, info in self.man["profiles"].items():
            arrs = []
            for sh in info["shards"]:
                p = root / prof / sh["file"]
                arrs.append(np.memmap(p, dtype=np.uint16, mode="r"))
            if not arrs:
                continue
            self.profiles[prof] = arrs
            tot += info["train_tokens"]
        for prof, info in self.man["profiles"].items():
            if prof in self.profiles:
                self.weights[prof] = info["train_tokens"] / tot
        #: ⭐ `--mix zh:7,en:2,code:1`：**显式指定采样配比**，覆盖「按存量比例采」。
        #: 为什么需要它：中文只切出 2.71B，而配方要 70% 中文 ⇒ 5B 的预算下
        #: 中文要被采 3.5B，也就是**同一份中文看 1.29 遍**。这在预训练里是常规做法
        #: （缺的那一路重复采），但**必须显式写出来、并在日志里能看见**，
        #: 否则「7:2:1 配方」这句话就是假的 —— 实际跑的是按存量比例。
        if mix:
            self.set_mix(mix)
        else:
            self.mix_spec = ""
        #: ⚠️ 这两段**必须留在 `__init__` 里**：第一次重构时我把新增的两个方法插在了
        #:    它们前面，结果它们变成了 `epochs_of` 里 `return` 之后的死代码 ——
        #:    `Shards` 少了 `val` 和 `total_tokens` 两个属性，而报错发生在
        #:    「读 head 里的 total_tokens」那一行，离真正的原因隔了 200 行。
        #:    是冒烟测试（`_smoke_curriculum.sh`）把它抓出来的，不是眼睛。
        self.val: dict[str, np.ndarray] = {}
        for prof in self.profiles:
            vp = root / prof / "val.bin"
            if vp.is_file():
                self.val[prof] = np.memmap(vp, dtype=np.uint16, mode="r")
        self.total_tokens = tot

    def set_mix(self, spec: str) -> None:
        """显式指定采样配比，覆盖「按存量比例采」。课程学习就是反复调它。

        为什么需要显式配比：中文只切出 7.0B，而配方要 70% 中文 ⇒ 5B 的预算下
        中文要被采 0.5 遍、英文要采 2.5 遍。这在预训练里是常规做法，
        但**必须显式写出来、并在日志里能看见**，否则「7:2:1 配方」这句话就是假的
        —— 实际跑的是按存量比例。

        ⚠️ 一门课里的每个 profile 被看几遍必须 ≤ 2–3 遍：同一份数据反复看不等于更多知识，
        只是把它背下来。`head["epochs"]` 会把这个数打出来，就是给这条规矩用的。
        """
        w: dict[str, float] = {}
        for kv in spec.split(","):
            k, v = kv.split(":")
            k = k.strip()
            if k in self.profiles:
                w[k] = float(v)
            elif float(v) > 0:
                raise SystemExit(f"❗ 配比里的 {k} 不存在（有 {list(self.profiles)}）")
        s = sum(w.values())
        self.weights = {k: v / s for k, v in w.items()}
        self.mix_spec = spec

    def epochs_of(self, weights: dict[str, float], tokens: float) -> dict[str, float]:
        """给定配比和 token 预算，算每个 profile 会被看几遍。

        ⚠️ `len(memmap)` 是**元素个数**（uint16 ⇒ 就是 token 数），不是字节数 ——
        差一个 2 倍会让"看几遍"算错一半，而那个错在 loss 曲线上看不出来。
        """
        out: dict[str, float] = {}
        for k, w in weights.items():
            have = sum(len(a) for a in self.profiles.get(k, []))
            out[k] = round(w * tokens / max(have, 1), 3)
        return out

    def batch(self, prof: str, batch: int, seq: int, rng: np.random.Generator):
        """从**一个** profile 里取一批连续窗口（不跨片、不跨 profile）。

        为什么一批只来自一个 profile：混着取的话，loss 里
        「中文在降、英文在升」会被平均掉，看起来正常，实际有一路在坏。
        分开取 + 分开记 loss，代价为零。
        """
        arrs = self.profiles[prof]
        #: 按 token 数加权选片（片大小不等，等概率选会让小片被过度采样）
        lens = np.array([len(x) for x in arrs], dtype=np.float64)
        i = int(rng.choice(len(arrs), p=lens / lens.sum()))
        arr = arrs[i]
        ix = rng.integers(0, len(arr) - seq - 1, size=batch)
        #: 用 numpy 取再转 torch：逐条切片拼 torch 张量在 32×1024 上要 3 ms，这里只要 0.2 ms
        out = np.stack([np.asarray(arr[j:j + seq + 1]) for j in ix])
        return torch.from_numpy(out.astype(np.int64))

    def pick_profile(self, rng: np.random.Generator) -> str:
        names = list(self.weights)
        p = np.array([self.weights[n] for n in names])
        return names[int(rng.choice(len(names), p=p / p.sum()))]


# ─────────────────────────────────────────────────────────────────────────────
# 训练
# ─────────────────────────────────────────────────────────────────────────────


def lr_scale(step: int, total: int, warmup: int, min_ratio: float) -> float:
    """warmup + cosine。**warmup 不能省** —— Muon 的更新是正交化的，
    第一步的范数就和梯度范数无关，没有 warmup 会在前几十步把权重打飞。"""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if step >= total:
        return min_ratio
    t = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))


def make_opt(model, args, muon_params, adamw_params):
    opts = {}
    if args.opt == "muon":
        opts["muon"] = Muon([p for _, p in muon_params], lr=args.lr_muon,
                            momentum=0.95, nesterov=True, ns_steps=5)
        #: ⚠️ 1 维参数（norm 的 scale）**不能进 Muon**：正交化对向量没定义，
        #:    实现里按 `max(1, rows/cols)**0.5` 缩放会退化成「按大小乱缩放」。
        opts["adamw"] = torch.optim.AdamW([p for _, p in adamw_params], lr=args.lr_adamw,
                                          betas=(0.9, 0.95), weight_decay=0.0)
    else:
        allp = [p for _, p in muon_params] + [p for _, p in adamw_params]
        opts["adamw"] = torch.optim.AdamW(allp, lr=args.lr_adamw,
                                          betas=(0.9, 0.95), weight_decay=0.1)
    return opts


def base_lrs(args) -> dict:
    return {"muon": args.lr_muon, "adamw": args.lr_adamw} if args.opt == "muon" \
        else {"adamw": args.lr_adamw}


@torch.no_grad()
def eval_val(model, shards, args, rng) -> dict:
    """跑验证集。**默认跑满，而且是确定性的。**

    ## 为什么要改（2026-10-16，A1/A2 跑到一半发现的）

    原来 `--eval-batches 4` ⇒ 每次评估每路只抽 **4 个窗口 = 4096 token**
    （验证集是 2,000,000 token/路，只抽到 0.2%），而且是**每次重新随机抽**。
    实测后果：A1 相邻两次评估的 val_mean 是

        3.1351 → 3.1968 → 3.3719 → 3.0512 → 3.1158 → 3.2220 → 2.9176 → 3.1227

    抖动 **±0.2~0.25 nat**（`code` 那一路在 1.664 和 2.437 之间跳），
    而同期 train loss 是平滑的 ⇒ **是量出来的东西不稳，不是模型不稳**。

    连带两个后果，都很贵：
      · A1 和 A2 的对比（差 0.2 nat）**落在噪声里**，方向靠三个点的符号一致撑着；
      · `best.pt` 是按这个指标挑的 ⇒ **挑出来的多半不是真最优**，而是那次抽样手气好。
        （A1 的全程最小 2.9176 出现在 step 44000，前后两次是 3.2220 和 3.1227 —— 典型。）

    所以现在：
      1. `--eval-batches 0`（默认）= **跑满整份验证集**；
      2. 抽样窗口**固定**（固定种子），同一个臂的每次评估看的是同一批窗口 ——
         否则曲线里的抖动混着"换了题"的方差，臂与臂之间没法比；
      3. 按 `--batch` 分块前向（跑满 200 万 token 一次性前向会 OOM：
         MLP 激活 2M×3584×2B 就是 14GB/层）。

    代价：每路 61 次前向，3 路约 27 秒，而 1000 步本身要 ~14 分钟 ⇒ **开销 3%**。
    """
    model.eval()
    out = {}
    for prof, arr in shards.val.items():
        seq = args.seq
        total_win = max(1, (len(arr) - 1) // seq)
        if args.eval_batches <= 0:
            ix = np.arange(total_win, dtype=np.int64)          #: 全量、确定性
        else:
            n = min(args.eval_batches, total_win)
            #: 固定种子：同一个臂每次评估必须看**同一批窗口**
            ix = np.random.default_rng(12345).integers(0, len(arr) - seq - 1, size=n)
        acc, n_done = 0.0, 0
        for i in range(0, len(ix), args.batch):
            part = ix[i:i + args.batch]
            xb = torch.from_numpy(np.stack([np.asarray(arr[j:j + seq + 1]) for j in part])
                                  .astype(np.int64)).to(args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ce_loss(model, xb, args.loss_chunk)
            #: 每个窗口一样长 ⇒ "均值的均值"就是整体均值，不用按 token 加权
            acc += float(loss) * len(part)
            n_done += len(part)
        out[prof] = acc / max(n_done, 1)
    model.train()
    return out


#: 交叉熵分块的粒度（行数）。`[B*T, 65536]` 一次性升 fp32 =
#: 32×1024×65536×4 B = **8.6 GB**，实测在 A1（SwiGLU + RoPE + QK-norm）上直接
#: `CUDA out of memory: Tried to allocate 8.00 GiB`。分块之后峰值只有
#: `chunk × 65536 × 4 B`，而**数值与一次性算完全一致**（就是分几次求和再除总数）。
LOSS_CHUNK = 4096


def ce_loss(model, xb, chunk: int = LOSS_CHUNK):
    """`(loss, logits)`：loss 用分块求和，不保留整块 fp32 logits。"""
    logits = model(xb[:, :-1])
    y = xb[:, 1:].reshape(-1)
    V = logits.size(-1)
    lf = logits.reshape(-1, V)
    total = None
    n = 0
    for i in range(0, lf.size(0), chunk):
        part = lf[i:i + chunk]
        s = F.cross_entropy(part.float(), y[i:i + chunk], reduction="sum")
        total = s if total is None else total + s
        n += part.size(0)
    return total / max(n, 1)


def parse_stages(spec: str) -> list[tuple[float, str]]:
    """课程表：`0.0|zh:5,en:2;0.5|zh:5,en:2,novel:1;0.8|zh:4,en:2,novel:1,code:1`

    左边是**进度比例**（0–1），右边是这一段用的 `--mix` 配比。
    第一段必须以 0.0 开头 —— 否则 0.0 到第二段起点之间没有配比可用，
    而这种"没配比"如果被默认成"按存量比例"，就等于课表静默失效。
    """
    out: list[tuple[float, str]] = []
    for part in (p.strip() for p in spec.split(";")):
        if not part:
            continue
        frac, sep, mix = part.partition("|")
        if not sep or not mix.strip():
            raise SystemExit(f"❗ 课程表格式错：{part!r}（应是 `进度|配比`）")
        out.append((float(frac), mix.strip()))
    out.sort(key=lambda x: x[0])
    if out and out[0][0] > 0.0:
        raise SystemExit(f"❗ 课程表第一段必须从 0.0 开始，现在是 {out[0][0]}")
    return out


def parse_seq_sched(spec: str) -> list[tuple[float, int]]:
    """序列长度课表：`0.0:2048;0.8:4096` —— 先短后长，最后阶段拉长。"""
    out: list[tuple[float, int]] = []
    for part in (p.strip() for p in spec.split(";")):
        if not part:
            continue
        frac, _, n = part.partition(":")
        out.append((float(frac), int(n)))
    out.sort(key=lambda x: x[0])
    return out


def _atomic_save(obj, path: pathlib.Path) -> None:
    """先写 `.tmp` 再 `os.replace` —— **别直接覆盖**。

    为什么要改：原来 `torch.save(..., latest_p)` 是**原地覆盖**同一个 1.0–1.2 GB 文件，
    写到一半被打断（掉线、OOM、磁盘满）就把唯一的最新权重写废，只能退回几小时前的 `best.pt`。
    `os.replace` 在同一文件系统上是原子的：要么是旧文件，要么是新文件，不会出现半个。
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rotate_ckpt(out_dir: pathlib.Path, tag: str, latest_p: pathlib.Path,
                 gstep: int, keep: int) -> None:
    """每 N 次存盘留一个**带步号的快照**，并按 `keep` 裁旧。

    为什么不每步都留：1.17 GB × 每 20 分钟一次会写爆 32 GB 的盘（盘满 = 整轮报废）。
    留快照的用处在「latest 被写坏」与「几百步后又想回去看一眼」两种情况下都救命。
    """
    if keep <= 0:
        return
    import shutil  # noqa: PLC0415  （只有这里用，放模块顶部没必要）
    snap = out_dir / f"{tag}.step{gstep}.pt"
    try:
        shutil.copyfile(latest_p, snap)
    except OSError as exc:                              # 盘满等：不致命，下一轮再来
        print(json.dumps({"warn": f"快照失败 {snap.name}: {type(exc).__name__}"},
                         ensure_ascii=False), flush=True)
        return
    olds = sorted(out_dir.glob(f"{tag}.step*.pt"),
                  key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or 0))
    for p in olds[:-keep]:
        p.unlink(missing_ok=True)
        print(json.dumps({"rotate": f"删掉 {p.name}"}, ensure_ascii=False), flush=True)


def main() -> int:
    from console_utf8 import enable_utf8_output
    enable_utf8_output()
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["modern", "legacy"], required=True)
    ap.add_argument("--opt", choices=["muon", "adamw"], required=True)
    ap.add_argument("--data", default="<CKPT_DIR>/corpus-65k")
    ap.add_argument("--mix", default="",
                    help="显式采样配比，如 `zh:7,en:2,code:1`；空=按存量比例")
    ap.add_argument("--out-dir", default="<CKPT_DIR>/pretrain500")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tokens", type=float, default=10e9, help="总 token 预算")
    #: ---- 从权重起跑（2026-10-17 加：为了把 A1/A2 补到满额 5e9）----
    #: ⚠️ **这不是 resume**。存盘里只有权重（bf16），**没有优化器状态**
    #:    （见下面保存那段的注释：存全套 Muon/AdamW 动量会 4–6 GB/次、把盘写爆）。
    #:    ⇒ 优化器动量归零 ⇒ 这是一条**新的运行**，接缝处曲线会有个小台阶。
    #:    所以产物要记成 `A1c`/`A2c` 这种新名字，**不能当成原运行的延续**。
    ap.add_argument("--init", default=None,
                    help="从这个 .pt 的 model 权重起跑（默认 None = 从零）")
    ap.add_argument("--step-offset", type=int, default=0,
                    help="全局步数偏移：lr 余弦与课程/长度调度都按 "
                         "(step+offset)/(steps+offset) 算，日志里的 step 也从 offset 起 ⇒ "
                         "接着一条老运行往下跑时，曲线是连续的")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--layers", type=int, default=None, help="默认按 arch 选（modern 24 / legacy 26）")
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    #: ④ `tie` 必须是**独立开关**（2026-10-16 加）。原来调用点写死 `tie=modern`，
    #:    于是"embedding 与 lm_head 共享权重"和"整套现代架构"绑死 ⇒ A1/A2 的对比里
    #:    tie 是**关不掉**的一个变量：那两条腿同时变了六项（RoPE/wpe、RMSNorm/LN、
    #:    SwiGLU/GELU、tie、GQA+QK-norm、Muon/AdamW），外加层数 24 vs 26（为对齐参数量）。
    #:    所以"现代架构赢 0.2 nat"是**整栈**的结论，不是任何单项的结论 ——
    #:    要做单项消融，先得让每个单项都能单独拨。
    #:    默认 `None` = **跟随 --arch**，这样 A1/A2/B1/B2 的既有行为逐位不变。
    ap.add_argument("--tie", action=argparse.BooleanOptionalAction, default=None,
                    help="embedding 与 lm_head 共享权重；默认跟随 --arch（modern=tie）")
    ap.add_argument("--mlp-ratio", type=float, default=2.7)
    ap.add_argument("--max-seq", type=int, default=4096)
    #: ⭐ 课程学习（2026-10-16 加）。为什么现在加：
    #:   实测我们 10B 语料的中位文档长度只有 168 字、58% 是资讯正文，
    #:   全称固定配比训练 ⇒ 模型只会"端着一句话说"。小模型的通用做法是
    #:   **前期多放干净的百科/教辅打底座 → 中期加对话/问答 → 后期加代码和推理**，
    #:   因为代码和长文本在早期会占掉太多容量预算。
    ap.add_argument("--curriculum", default="",
                    help='分阶段配比，如 "0.0|zh:5,en:2,novel:1;0.5|zh:5,en:2,novel:1,qa:1;0.8|zh:4,en:2,qa:1,code:1"')
    ap.add_argument("--seq-schedule", default="",
                    help='分阶段序列长度，如 "0.0:2048;0.8:4096"（换长度时自动调 batch 保持 tokens/step 不变）')
    ap.add_argument("--lr-muon", type=float, default=0.02)
    ap.add_argument("--lr-adamw", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-ratio", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="激活检查点：1B 档单卡放不下时开；时间 +30%%，显存降一大截")
    ap.add_argument("--loss-chunk", type=int, default=LOSS_CHUNK,
                    help="交叉熵分块的行数；调小省显存，调大略快")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=0,
                    help="每次评估抽多少个窗口；**0=跑满整份验证集**（默认）。"
                         "原来的默认值 4 只抽到验证集的 0.2%%，val_mean 抖动 ±0.2 nat，"
                         "A1/A2 的对比就落在这个噪声里 —— 别再调小")
    ap.add_argument("--ckpt-every", type=int, default=500)
    #: 快照与保留份数（2026-10-18 加）：每 `--rotate-every` 次存盘留一个 `{tag}.step{N}.pt`，
    #: 只保留最近 `--keep-ckpts` 个。默认每 10 次（≈5,000 步 ≈3.3 小时）留一份，留 3 份
    #: ⇒ 盘上多占约 3.5 GB，换「latest 被写坏 / 想回退几百步」两条退路。
    ap.add_argument("--rotate-every", type=int, default=10,
                    help="每多少次存盘留一个带步号的快照（0 = 不留）")
    ap.add_argument("--keep-ckpts", type=int, default=3,
                    help="带步号快照保留几份（只在这里用的到；latest.pt 始终保留）")
    ap.add_argument("--smoke", action="store_true", help="只跑 30 步，验证能学、测吞吐")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    modern = args.arch == "modern"
    args.layers = args.layers or (24 if modern else 26)
    hidden = int(round(args.d * args.mlp_ratio / 128) * 128)

    tag = args.tag or f"{args.arch}-{args.opt}"
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = out_dir / f"{tag}.jsonl"
    latest_p = out_dir / f"{tag}.latest.pt"
    best_p = out_dir / f"{tag}.best.pt"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    shards = Shards(args.data, mix=args.mix)
    stages = parse_stages(args.curriculum)
    seq_sched = parse_seq_sched(args.seq_schedule)
    if stages:
        #: 课表里的第一段就是起点配比：起点不同的话，`--mix` 和课表会各说各话
        shards.set_mix(stages[0][1])
    #: 序列长度课表：第一段必须是**启动参数里的那个长度**，否则 `--seq` 是空话
    if seq_sched and seq_sched[0][1] != args.seq:
        raise SystemExit(f"❗ 序列课表第一段是 {seq_sched[0][1]}，而 --seq 是 {args.seq}"
                         f"（两者必须一致，否则前段长度没有定义）")
    for _, n in seq_sched:
        if n > args.max_seq:
            raise SystemExit(f"❗ 序列课表要 {n}，但 --max-seq 只有 {args.max_seq}（RoPE 表不够长）")
    #: ④ tie 可以被 `--tie/--no-tie` 单独拨；不给就跟随 arch（= 历史行为）
    tie = modern if args.tie is None else bool(args.tie)
    model = GPT500(vocab=shards.vocab, d=args.d, n_layer=args.layers, n_head=args.heads,
                   n_kv=args.kv_heads, hidden=hidden, max_seq=args.max_seq,
                   modern=modern, tie=tie).to(args.device)
    model.grad_ckpt = bool(getattr(args, "grad_ckpt", False))
    #: ---- `--init`：从权重起跑 ----
    #: 判据必须打出来：**加载了几个张量、有没有缺/多** ——
    #: "加载成功"和"加载对了"是两件事（缺一半键也能"成功"）。
    init_info = None
    if args.init:
        _ck = torch.load(args.init, map_location="cpu", weights_only=False)
        _sd = _ck.get("model") if isinstance(_ck, dict) else _ck
        if _sd is None:
            raise SystemExit(f"❗ {args.init} 里没有 `model` 这个键")
        _miss, _unexp = model.load_state_dict(_sd, strict=False)
        init_info = {"init": str(args.init),
                     "init_step": (_ck.get("step") if isinstance(_ck, dict) else None),
                     "init_done": (_ck.get("done") if isinstance(_ck, dict) else None),
                     "init_val_mean": (_ck.get("val_mean") if isinstance(_ck, dict) else None),
                     "missing_keys": len(_miss), "unexpected_keys": len(_unexp)}
        del _ck, _sd
        print(json.dumps(init_info, ensure_ascii=False), flush=True)
        if _miss or _unexp:
            print(f"⚠️ 加载不干净：缺 {list(_miss)[:3]} · 多 {list(_unexp)[:3]}", flush=True)
    total, nonemb = model.n_params()
    muon_p, adamw_p = model.param_groups()
    opts = make_opt(model, args, muon_p, adamw_p)

    tok_per_step = args.batch * args.seq * args.grad_accum
    steps = max(1, int(round(args.tokens / tok_per_step)))
    #: 全局步数：接着一条老运行往下跑时（`--step-offset`），lr 余弦 / 课程 / 长度调度
    #: 都必须按**全局**进度算 —— 否则"接着跑"会把学习率重置回余弦起点，
    #: 那已经不是"把这条跑完"，而是"换了个配方重跑"✗
    OFF = max(0, int(args.step_offset or 0))
    gtotal = steps + OFF
    if args.smoke:
        steps, args.log_every, args.eval_every, args.ckpt_every = 30, 5, 15, 15

    head = {
        "tag": tag, "arch": args.arch, "opt": args.opt, "params_total": total,
        "params_non_embedding": nonemb, "d": args.d, "layers": args.layers,
        "heads": args.heads, "kv_heads": args.kv_heads, "hidden": hidden,
        "tie": tie, "tie_source": "flag" if args.tie is not None else "arch",
        "seq": args.seq, "batch": args.batch, "accum": args.grad_accum,
        "tokens_per_step": tok_per_step, "steps": gtotal, "steps_this_run": steps,
        "tokens_planned": steps * tok_per_step,
        #: `--init` / `--step-offset` 的血统必须进 head —— 不然事后没人能说出
        #: "这条是从哪份权重、第几步接着跑的"（这正是 xlv16/xlv17 查不下去的原因）
        "step_offset": OFF, "init": init_info,
        "lr_muon": args.lr_muon if args.opt == "muon" else None,
        "lr_adamw": args.lr_adamw, "warmup": args.warmup, "clip": args.clip,
        "seed": args.seed, "data": str(args.data), "eos": shards.eos,
        "corpus_tokens": shards.total_tokens, "mix": shards.weights,
        "mix_spec": shards.mix_spec,
        #: ⭐ **每一条被看几遍**必须写进日志：`--mix` 要 70% 中文而中文只有 2.71B，
        #: 5B 的预算下中文就要看 1.29 遍。不记这个数，「7:2:1 配方」就是一句空话。
        "epochs": {k: round(shards.weights[k] * steps * tok_per_step
                            / max(sum(len(a) for a in shards.profiles[k]), 1), 3)
                   for k in shards.weights},
        "curriculum": args.curriculum or None,
        "seq_schedule": args.seq_schedule or None,
        "stage_plan": [{"at": f, "mix": s} for f, s in stages] or None,
        "muon_tensors": len(muon_p), "adamw_tensors": len(adamw_p),
        "torch": torch.__version__, "smoke": args.smoke,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    print(json.dumps(head, ensure_ascii=False, indent=1), flush=True)

    base = base_lrs(args)
    model.train()
    t0 = time.time()
    losses: list[float] = []
    tr = {"total": 0.0, "count": 0}
    prof_tr: dict[str, list[float]] = {}
    #: ① 梯度范数必须**记下来**（2026-10-16 加）。原来 `clip_grad_norm_(...)` 的返回值
    #:    被直接丢掉了 —— 只有"裁剪在生效"这个事实，看不到"裁剪前是多少"。
    #:    而 |grad| 恰恰是"这个 lr 合不合适、有没有在爆、换课程段有没有把梯度顶起来、
    #:    两条臂从哪一步开始分叉"的**唯一**直接证据。做多 seed 和 lr 扫描时没有它，
    #:    只能看着两条 loss 曲线说"不知道为什么不一样"。
    gn_tr: list[float] = []
    #: 课程学习的游标：`stage_i` / `seq_i` 指向当前生效的那一段
    stage_i, seq_i = 0, 0

    def apply_schedule(step: int) -> None:
        """按进度切课程段。⚠️ 切换必须**打进日志**——静默换配比 = 事后无法解释 loss 的台阶。"""
        nonlocal stage_i, seq_i
        while stage_i + 1 < len(stages) and step >= stages[stage_i + 1][0] * gtotal:
            stage_i += 1
            shards.set_mix(stages[stage_i][1])
            print(json.dumps({"step": step, "curriculum_stage": stage_i,
                              "mix_spec": shards.mix_spec,
                              "epochs_full_run": shards.epochs_of(
                                  shards.weights, steps * tok_per_step)},
                             ensure_ascii=False), flush=True)
        while seq_i + 1 < len(seq_sched) and step >= seq_sched[seq_i + 1][0] * gtotal:
            seq_i += 1
            new_seq = seq_sched[seq_i][1]
            #: 换长度时把 batch 反算回去，**保持 tokens/step 不变** ——
            #: 否则换长度会顺带改掉学习率日程对应的 token 进度，两件事被混在一起，
            #: 之后就没法说"loss 的台阶是长上下文带来的还是步数带来了"。
            args.batch = max(1, tok_per_step // (new_seq * args.grad_accum))
            print(json.dumps({"step": step, "seq": new_seq, "batch": args.batch,
                              "tokens_per_step": args.batch * new_seq * args.grad_accum},
                             ensure_ascii=False), flush=True)
            args.seq = new_seq

    for step in range(steps):
        gstep = step + OFF          #: 全局步数：**写进日志与产物的是它**
        apply_schedule(gstep)
        s = lr_scale(gstep, gtotal, args.warmup, args.min_ratio)
        for name, opt in opts.items():
            for g in opt.param_groups:
                g["lr"] = base[name] * s
        dt_batch = 0.0
        for _ in range(args.grad_accum):
            prof = shards.pick_profile(rng)
            xb = shards.batch(prof, args.batch, args.seq, rng).to(args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ce_loss(model, xb, args.loss_chunk)
            loss.backward()
            lv = float(loss.detach())
            tr["total"] += lv
            tr["count"] += 1
            prof_tr.setdefault(prof, []).append(lv)
        #: ① 记下**裁剪前**的总范数（`clip_grad_norm_` 的返回值就是裁剪前的值）。
        #:    `--clip 0` 时传 inf：算得出范数、但等价于不裁剪 ⇒ 两种情形都有数可看。
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                  args.clip or float("inf")))
        gn_tr.append(gn)
        for opt in opts.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        if gstep % args.log_every == 0 or step == steps - 1:
            el = time.time() - t0
            done = (step + 1) * tok_per_step
            tps = done / max(el, 1e-9)
            #: `pct` 按**全局**算：接着老运行跑时，进度条要接着它的百分比往上走
            pct = (gstep + 1) / gtotal * 100
            eta_h = (steps - step - 1) * tok_per_step / max(tps, 1e-9) / 3600
            rec = {"step": gstep, "of": gtotal, "local_step": step,
                   "loss": round(tr["total"] / max(tr["count"], 1), 4),
                   "lr_scale": round(s, 4), "tok_per_s": round(tps), "pct": round(pct, 2),
                   "eta_h": round(eta_h, 2), "elapsed_min": round(el / 60, 1),
                   #: ① 梯度范数：窗口内的**均值与最大值**都记 —— 均值看趋势，
                   #:    最大值抓尖峰（尖峰才是"要炸"的信号，均值会把它平均掉）。
                   "grad_norm": round(sum(gn_tr) / max(len(gn_tr), 1), 3),
                   "grad_norm_max": round(max(gn_tr), 3) if gn_tr else None,
                   "clip": args.clip,
                   #: 显存峰值写进日志 —— 「够不够」这件事不能靠感觉，
                   #: 上一次 A1 就是在这里无声无息撞墙的（一次性 8 GB 的 fp32 logits）。
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   #: ⭐ 序列长度必须进日志：`--seq-schedule` 在 80% 处把 2048 拉到 4096，
                   #: val 的窗口跟着翻倍 ⇒ **val 会出现一次"整体系性下台阶"**（三条 profile 同时掉）。
                   #: 2026-10-20 M500L 就因此看起来"凭空好了 0.27 nat"，其实是换尺子。
                   "seq": args.seq,
                   "per_prof": {k: round(sum(v) / len(v), 3) for k, v in prof_tr.items()}}
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            with open(log_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tr = {"total": 0.0, "count": 0}
            prof_tr = {}
            gn_tr = []

        if step > 0 and gstep % args.eval_every == 0:
            vl = eval_val(model, shards, args, rng)
            vm = sum(vl.values()) / len(vl)
            print(json.dumps({"step": gstep, "val": {k: round(v, 4) for k, v in vl.items()},
                              "val_mean": round(vm, 4)}, ensure_ascii=False), flush=True)
            with open(log_p, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": gstep, "val": vl, "val_mean": vm},
                                   ensure_ascii=False) + "\n")
            if not best_p.is_file() or vm < json.loads(
                    (out_dir / f"{tag}.best.json").read_text())["val_mean"] \
                    if (out_dir / f"{tag}.best.json").is_file() else True:
                _atomic_save({"model": {k: v.half() for k, v in model.state_dict().items()},
                              "head": head, "step": gstep, "val_mean": vm}, best_p)
                (out_dir / f"{tag}.best.json").write_text(
                    json.dumps({"val_mean": vm, "step": gstep}), encoding="utf-8")

        if step > 0 and gstep % args.ckpt_every == 0:
            #: ⚠️ **只存权重（bf16），不存优化器状态**。存全套的话 AdamW/Muon 的
            #:    动量是参数的 1–2 倍大 ⇒ 每条臂每次 4–6 GB，两条臂在 24 GB 的盘上
            #:    直接写爆（盘满 = 整轮报废）。代价：从 checkpoint 续训等于
            #:    「热重启」（优化器动量归零），不是逐位续。这一轮是单次 33 小时的通宵，
            #:    可接受的取舍 —— 写在这里，免得下次以为是「能无缝续」。
            #: 存盘改**原子写**（tmp + os.replace），并每 `--rotate-every` 次留一个带步号快照，
            #: 见 `_atomic_save` / `_rotate_ckpt` 的注释（原地覆盖一次写坏就只剩 best）。
            _atomic_save({"model": {k: v.half() for k, v in model.state_dict().items()},
                          "head": head, "step": gstep}, latest_p)
            print(json.dumps({"step": gstep, "ckpt": str(latest_p),
                              "mb": round(latest_p.stat().st_size / 1e6)}, ensure_ascii=False),
                  flush=True)
            if args.rotate_every > 0 and (gstep // args.ckpt_every) % args.rotate_every == 0:
                _rotate_ckpt(out_dir, tag, latest_p, gstep, args.keep_ckpts)

    el = time.time() - t0
    _atomic_save({"model": {k: v.half() for k, v in model.state_dict().items()},
                  "head": head, "step": gtotal, "done": True}, latest_p)
    summary = {**head, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "seconds": round(el, 1), "tok_per_s": round(steps * tok_per_step / el),
               "ckpt": str(latest_p), "size_mb": round(latest_p.stat().st_size / 1e6)}
    (out_dir / f"{tag}.done.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("✅ 完成 " + json.dumps({k: summary[k] for k in
                                   ("tag", "params_total", "steps", "seconds", "tok_per_s")},
                                  ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
