"""KV cache 的三条硬约束，一条一条钉住。

写在最前面：**KV cache 不动权重**。它只改"前向怎么算"，`state_dict()` 前后逐键
相同，所以老的 `.pt` 直接 `load_state_dict` 就能吃上加速 —— 这既是最容易被误传
的一句（"要重训/要转格式"），也是最容易在改动里被破坏的一条（不小心复制了权重，
就会多占一倍内存、且加载出来的权重和原来不是同一份）。所以：

1. 套上适配器之后，参数**逐键相同、逐个 `data_ptr` 相同**（没有复制、没有重排）；
2. 有 cache 与无 cache 的贪心解码**逐 token 相同**（不是"差不多"，是完全一致）；
3. 位置编码的两支都得对：`modern=True`（RoPE）与 `legacy`（可学习 `wpe`，必须补
   `start_pos` 偏移）。只测 RoPE 会漏掉后者，而老臂走的就是后者。

跑法：`python -m pytest tests/test_kv_adapter.py -q`（CPU，几秒）。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

torch = pytest.importorskip("torch")

from research.pretrain500 import GPT500, wrap_cached  # noqa: E402


def _tiny(modern: bool) -> GPT500:
    """小到能在 CPU 上秒级跑完，但结构与真模型一致（GQA、tie、同一份 forward）。"""
    torch.manual_seed(0)
    m = GPT500(vocab=512, d=64, n_layer=2, n_head=4, n_kv=2, hidden=128,
               max_seq=128, modern=modern, tie=True)
    m.eval()
    return m


def _greedy_plain(m, prompt, steps: int) -> list[int]:
    """无 cache：每个 token 都把整段重算一遍（改动前的行为，也是正确性基准）。"""
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(steps):
            logits = m(torch.tensor([ids], dtype=torch.long))
            nxt = int(logits[0, -1].argmax())
            ids.append(nxt)
    return ids


def _greedy_cached(wrapped, prompt, steps: int) -> list[int]:
    """有 cache：第一次整段 prefill，之后每次只喂一个新 token。"""
    ids = list(prompt)
    past = None
    with torch.no_grad():
        for _ in range(steps):
            cur = torch.tensor([ids if past is None else ids[-1:]], dtype=torch.long)
            logits, past = wrapped(cur, past)
            ids.append(int(logits[0, -1].argmax()))
    return ids


@pytest.mark.parametrize("modern", [True, False], ids=["rope", "wpe"])
def test_cache_matches_plain_decode(modern: bool) -> None:
    """有 cache / 无 cache 的贪心解码必须**逐个 token 相同**。"""
    m = _tiny(modern)
    w = wrap_cached(m)
    prompt = [7, 11, 13, 17, 19, 23, 29, 31]
    plain = _greedy_plain(m, prompt, steps=16)
    cached = _greedy_cached(w, prompt, steps=16)
    assert cached == plain, f"cache 改变了输出：{cached} != {plain}"


@pytest.mark.parametrize("modern", [True, False], ids=["rope", "wpe"])
def test_cache_returns_real_past(modern: bool) -> None:
    """`past` 必须真的回来（长度逐层+1），否则就是在重算整段。"""
    m = _tiny(modern)
    w = wrap_cached(m)
    with torch.no_grad():
        logits, past = w(torch.tensor([[3, 5, 7, 9]], dtype=torch.long), None)
        assert past is not None, "适配器又把 past 丢了（那就是 O(T²) 的老 bug）"
        assert len(past) == 2, "每层一个 (k, v)"
        assert past[0][0].size(2) == 4, "prefill 之后 key 长度应等于提示长度"
        for step in range(1, 4):
            _, past = w(torch.tensor([[11]], dtype=torch.long), past)
            assert past[0][0].size(2) == 4 + step


def test_weights_untouched() -> None:
    """套适配器不搬权重：逐键相同、`data_ptr` 相同、参数个数不变。"""
    m = _tiny(True)
    before = {k: v.data_ptr() for k, v in m.state_dict().items()}
    n_before = sum(p.numel() for p in m.parameters())
    w = wrap_cached(m)
    assert w is not m
    after = {k: v.data_ptr() for k, v in m.state_dict().items()}
    assert after == before, "适配器复制了权重（老 .pt 加载后就不再是同一份了）"
    assert sum(p.numel() for p in m.parameters()) == n_before
    assert w.eval() is m          # 透传，不是包装后的新对象


def test_wrap_is_idempotent() -> None:
    """重复套不叠层：页面每次切臂都会重新走 `_load`，别再包一层。"""
    m = _tiny(True)
    w1 = wrap_cached(m)
    assert wrap_cached(w1) is w1
