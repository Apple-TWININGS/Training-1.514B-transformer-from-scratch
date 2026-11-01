"""test_attention.py — 模型前向与注意力掩码测试。"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# 保证能 import 项目内模块（在项目根运行 pytest）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.gpt import GPT, GPTConfig  # noqa: E402


def test_attention_shape():
    """前向输出形状正确。"""
    cfg = GPTConfig(vocab_size=100, n_embd=32, n_head=4, block_size=64)
    model = GPT(cfg)
    x = torch.randint(0, 100, (2, 64))
    logits, past = model(x)
    assert logits.shape == (2, 64, 100)
    # KV cache 每层返回 (K, V)
    assert len(past) == cfg.n_layer
    assert past[0][0].shape == (2, 4, 64, 8)


def test_attention_is_causal():
    """因果掩码：位置 i 只依赖 0..i。"""
    cfg = GPTConfig(vocab_size=50, n_embd=16, n_head=2, block_size=16, dropout=0.0)
    model = GPT(cfg).eval()

    # 输入 [a, b] 时，第二个位置的 logits 不应受到未来影响。
    # 用同一个 token 序列，分别取位置 0 与位置 1 的输出，验证位置 0 输出一致。
    with torch.no_grad():
        x = torch.randint(0, 50, (1, 2))
        logits_full, _ = model(x)
        logits_0, _ = model(x[:, :1])
        # 位置 0 的 logits 应与只看单 token 时一致（无未来信息）
        assert torch.allclose(logits_full[0, 0], logits_0[0, 0], atol=1e-5)


def test_weight_tied():
    """输入 embedding 与输出头权重绑定。"""
    cfg = GPTConfig(vocab_size=100, n_embd=32, n_head=4)
    model = GPT(cfg)
    assert model.transformer.wte.weight is model.lm_head.weight


def test_num_params():
    """参数量可计算且为正。"""
    cfg = GPTConfig(vocab_size=100, n_embd=32, n_head=4, n_layer=2)
    model = GPT(cfg)
    assert model.num_params() > 0


# ---------------------------------------------------------------------------
# SDPA 改造的正确性验证
#
# 手写 q@kᵀ + softmax 会物化 (B,H,T,T) 注意力矩阵（fp32 下 B=32/H=12/T=1024
# 单层即 1.6 GB），放大模型时直接 OOM。改用 F.scaled_dot_product_attention 后，
# 必须证明三条分支与手写实现**数值等价**，否则性能优化就是在偷换语义。
# ---------------------------------------------------------------------------


def _manual_attention(attn, x: torch.Tensor, layer_past=None) -> torch.Tensor:
    """用手写 q@kᵀ + softmax 复现注意力输出，作为 SDPA 的等价性参照。"""
    B, T, C = x.size()
    q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
    head, hd = attn.n_head, attn.head_dim
    q = q.view(B, T, head, hd).transpose(1, 2)
    k = k.view(B, T, head, hd).transpose(1, 2)
    v = v.view(B, T, head, hd).transpose(1, 2)

    if layer_past is not None:
        past_k, past_v = layer_past
        k = torch.cat([past_k, k], dim=2)
        v = torch.cat([past_v, v], dim=2)

    T_total = k.size(2)
    cache_len = T_total - T

    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
    if cache_len == 0:
        tril = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        att = att.masked_fill(~tril, float("-inf"))
    elif T > 1:
        rows = torch.arange(T, device=x.device).view(T, 1)
        cols = torch.arange(T_total, device=x.device).view(1, T_total)
        allow = (cols <= (cache_len + rows)).view(1, 1, T, T_total)
        att = att.masked_fill(~allow, float("-inf"))

    att = F.softmax(att, dim=-1)
    y = att @ v
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return attn.c_proj(y)


def _small_model(n_layer=2, block_size=32):
    cfg = GPTConfig(
        vocab_size=64, n_embd=32, n_head=4, n_layer=n_layer,
        block_size=block_size, dropout=0.0,
    )
    return GPT(cfg).eval()


def test_sdpa_matches_manual_no_cache():
    """分支 1：cache_len=0 且 T>1（prefill / 训练，走 is_causal）。"""
    model = _small_model()
    attn = model.transformer.h[0].attn
    x = torch.randn(2, 32, model.config.n_embd)
    with torch.no_grad():
        out_sdpa, _ = attn(x)
        out_manual = _manual_attention(attn, x)
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)


def test_sdpa_matches_manual_single_token():
    """分支 2：cache_len=0 且 T=1。"""
    model = _small_model()
    attn = model.transformer.h[0].attn
    x = torch.randn(2, 1, model.config.n_embd)
    with torch.no_grad():
        out_sdpa, _ = attn(x)
        out_manual = _manual_attention(attn, x)
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)


def test_sdpa_matches_manual_decode_with_cache():
    """分支 3：带缓存且 T=1（逐 token 解码，无掩码）。"""
    model = _small_model()
    attn = model.transformer.h[0].attn
    prefix = torch.randn(2, 9, model.config.n_embd)
    step = torch.randn(2, 1, model.config.n_embd)
    with torch.no_grad():
        _, cache = attn(prefix)
        out_sdpa, _ = attn(step, cache)
        out_manual = _manual_attention(attn, step, cache)
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)


def test_sdpa_matches_manual_multi_token_with_cache():
    """分支 4：带缓存且 T>1（query 相对缓存有偏移，需显式因果掩码）。"""
    model = _small_model()
    attn = model.transformer.h[0].attn
    prefix = torch.randn(2, 7, model.config.n_embd)
    x = torch.randn(2, 20, model.config.n_embd)
    with torch.no_grad():
        _, cache = attn(prefix)
        out_sdpa, _ = attn(x, cache)
        out_manual = _manual_attention(attn, x, cache)
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)


def test_kv_cache_incremental_matches_full_forward():
    """逐 token 解码（用 KV cache）必须与一次全序列前向完全一致。

    这一条同时验证了位置偏移、三条掩码分支与缓存拼接的整体正确性 ——
    任何一处掩码写错，增量解码的结果都会与全序列前向偏离。
    """
    model = _small_model(block_size=32)
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        full, _ = model(x)
        past = None
        steps = []
        for t in range(x.size(1)):
            out, past = model(x[:, t : t + 1], past)
            steps.append(out)
        incremental = torch.cat(steps, dim=1)
    assert torch.allclose(full, incremental, atol=1e-5)


def test_no_causal_bias_buffer_left():
    """确认 (1,1,block,block) 的常驻掩码 buffer 已移除。"""
    model = _small_model()
    for block in model.transformer.h:
        assert not hasattr(block.attn, "bias")
