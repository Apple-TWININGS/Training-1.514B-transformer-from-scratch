"""``models/hf_wrapper.py`` 的单元测试。

这一层是为了让模型能被**标准工具链**加载与评测（必须用 HuggingFace Transformers
实现、且能无需微调直接给文本打分）。因此测试重点是**互操作的正确性**，
而不是模型本身（后者由 ``test_attention.py`` 覆盖）。

transformers 不可用时整个模块跳过。
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from data.tokenizers import build_from_spec  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402
from models.hf_wrapper import (  # noqa: E402
    GPTForCausalLM,
    GPTLMConfig,
    from_native,
    minimal_pair_accuracy,
    score_text,
)

CORPUS = (
    "清华大学计算机系。他走进房间，看见桌上有一本书。"
    "机器学习与深度学习。葡萄很好吃，天地玄黄宇宙洪荒。"
) * 10
IN_VOCAB = "清华大学计算机系"
ALSO_IN_VOCAB = "天地玄黄宇宙洪荒"


def _cfg(vocab_size: int = 200) -> GPTLMConfig:
    return GPTLMConfig(
        vocab_size=vocab_size, n_layer=2, n_head=2, n_embd=64, n_positions=64
    )


@pytest.fixture(scope="module")
def tokenizer():
    return build_from_spec("char", vocab_text=CORPUS)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def test_config_roundtrip():
    cfg = _cfg()
    native = cfg.to_native()
    back = GPTLMConfig.from_native(native)
    assert back.to_native() == native


def test_config_exposes_hf_gpt2_field_names():
    """HF 生态按 GPT-2 字段名访问配置，缺失会让 generate 直接报错。"""
    cfg = _cfg()
    assert cfg.num_hidden_layers == cfg.n_layer
    assert cfg.hidden_size == cfg.n_embd
    assert cfg.num_attention_heads == cfg.n_head
    assert cfg.max_position_embeddings == cfg.n_positions
    assert cfg.model_type == "scratch_gpt"


# ---------------------------------------------------------------------------
# 前向与权重
# ---------------------------------------------------------------------------
def test_forward_shapes_and_loss():
    model = GPTForCausalLM(_cfg())
    ids = torch.randint(0, 200, (2, 16))
    out = model(input_ids=ids)
    assert out.logits.shape == (2, 16, 200)
    assert out.loss is None
    out2 = model(input_ids=ids, labels=ids)
    assert out2.loss is not None and torch.isfinite(out2.loss)


def test_from_native_is_numerically_identical():
    """from_native 必须共享权重、结果逐位相同（不是"接近"）。"""
    native = GPT(GPTConfig(vocab_size=200, n_layer=2, n_head=2, n_embd=64, block_size=64))
    native.eval()
    hf = from_native(native)
    hf.eval()
    ids = torch.randint(0, 200, (2, 16))
    with torch.no_grad():
        a, _ = native(ids)
        b = hf(input_ids=ids).logits
    assert torch.equal(a, b)


def test_weights_are_tied():
    model = GPTForCausalLM(_cfg())
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_tied_weights_key_is_a_dict():
    """回归：transformers 5.x 要求 _tied_weights_keys 是 dict；
    传 list 会在 save_pretrained 里炸（'list' object has no attribute 'keys'）。"""
    assert isinstance(GPTForCausalLM._tied_weights_keys, dict)
    assert GPTForCausalLM._tied_weights_keys


def test_post_init_was_called():
    """回归：all_tied_weights_keys 由 post_init() 设置，漏调会让
    from_pretrained 报 AttributeError。"""
    model = GPTForCausalLM(_cfg())
    assert hasattr(model, "all_tied_weights_keys")


def test_padding_mask_is_rejected_loudly():
    """我们不支持 padding mask —— 必须报错，不能静默给出错误结果。"""
    model = GPTForCausalLM(_cfg())
    ids = torch.randint(0, 200, (2, 16))
    mask = torch.ones_like(ids)
    mask[1, 8:] = 0
    with pytest.raises(NotImplementedError, match="padding mask"):
        model(input_ids=ids, attention_mask=mask)


# ---------------------------------------------------------------------------
# 保存 / 加载
# ---------------------------------------------------------------------------
def test_save_and_load_roundtrip(tmp_path):
    model = GPTForCausalLM(_cfg())
    model.eval()
    model.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "model.safetensors").exists()

    reloaded = GPTForCausalLM.from_pretrained(tmp_path)
    reloaded.eval()
    ids = torch.randint(0, 200, (2, 16))
    with torch.no_grad():
        a = model(input_ids=ids).logits
        b = reloaded(input_ids=ids).logits
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 似然打分（零样本评测要求的接口）
# ---------------------------------------------------------------------------
def test_score_text_returns_consistent_accounting(tokenizer):
    model = GPTForCausalLM(_cfg(vocab_size=len(tokenizer))).eval()
    r = score_text(model, tokenizer, IN_VOCAB)
    ids = tokenizer.encode(IN_VOCAB)
    assert r["n_tokens"] == len(ids) - 1  # 位置 i 预测 i+1
    assert r["n_bytes"] == tokenizer.total_bytes(ids[1:])
    assert r["n_oov"] == 0
    assert r["bpb"] > 0


def test_score_text_flags_oov_instead_of_silently_returning_nan(tokenizer):
    """词表外字符落成 <unk>（字节长度 0）时，必须报出 n_oov。

    静默接受 nan 会让跨分词器比较悄悄失真 —— 这是本项目反复踩到的坑。
    """
    model = GPTForCausalLM(_cfg(vocab_size=len(tokenizer))).eval()
    r = score_text(model, tokenizer, "𠀀𠀀𠀀不在词表里的字")
    assert r["n_oov"] > 0
    assert r["n_bytes"] == 0
    assert r["bpb"] != r["bpb"]  # nan


def test_minimal_pair_accuracy_skips_oov_pairs(tokenizer):
    model = GPTForCausalLM(_cfg(vocab_size=len(tokenizer))).eval()
    pairs = [(IN_VOCAB, ALSO_IN_VOCAB), ("𠀀𠀀𠀀", IN_VOCAB)]
    with pytest.warns(UserWarning, match="因含 OOV 被跳过"):
        acc = minimal_pair_accuracy(model, tokenizer, pairs, normalize="bpb")
    assert 0.0 <= acc <= 1.0


def test_minimal_pair_accuracy_returns_fraction(tokenizer):
    model = GPTForCausalLM(_cfg(vocab_size=len(tokenizer))).eval()
    pairs = [(IN_VOCAB, ALSO_IN_VOCAB), (ALSO_IN_VOCAB, IN_VOCAB)]
    for norm in ("sum", "mean", "bpb"):
        acc = minimal_pair_accuracy(model, tokenizer, pairs, normalize=norm)
        assert acc in (0.0, 0.5, 1.0)


def test_minimal_pair_accuracy_rejects_bad_normalize(tokenizer):
    model = GPTForCausalLM(_cfg(vocab_size=len(tokenizer))).eval()
    with pytest.raises(ValueError, match="normalize"):
        minimal_pair_accuracy(model, tokenizer, [], normalize="bogus")


# ---------------------------------------------------------------------------
# 生成正确性
# ---------------------------------------------------------------------------
def test_generate_matches_manual_greedy_decode():
    """HF generate 的结果必须与手写 KV-cache 贪心循环**逐位相同**。

    这条同时覆盖：缓存格式转换（Cache ↔ legacy tuple）、以及
    prepare_inputs_for_generation 里"空 Cache 不等于 None"这个坑。
    空 Cache 被误判为"已有内容"会导致 prefill 只喂最后一个 token，
    生成结果会偏离但**不报错**。
    """
    model = GPTForCausalLM(_cfg())
    model.eval()
    prompt = torch.randint(0, 200, (1, 6))

    gen = model.generate(
        input_ids=prompt, max_new_tokens=4, do_sample=False, use_cache=True
    )

    ids = prompt.clone()
    past = None
    with torch.no_grad():
        for _ in range(4):
            step = ids[:, -1:] if past is not None else ids
            logits, past = model.gpt(step, past)
            nxt = logits[:, -1, :].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)

    assert torch.equal(gen, ids), "HF generate 与手写 KV-cache 解码不一致"


def test_prepare_inputs_respects_is_first_iteration():
    """回归：第一次迭代必须喂**完整**输入。

    实测 transformers 5.5.3 在第一步传入的是**已初始化**的 DynamicCache，
    因此不能靠"缓存非空"判断。若第一步被截断成单 token，prefill 就丢了提示词 ——
    生成结果偏离正确值但不报错（见 test_generate_matches_manual_greedy_decode）。
    """
    from transformers.cache_utils import DynamicCache

    model = GPTForCausalLM(_cfg())
    prompt = torch.randint(0, 200, (1, 6))
    filled = DynamicCache()
    k = torch.randn(1, 2, 6, 32)
    filled.update(k, k, 0)

    # 第一次迭代：即使缓存非空，也必须原样喂完整输入
    first = model.prepare_inputs_for_generation(
        prompt, past_key_values=filled, is_first_iteration=True
    )
    assert first["input_ids"].shape == prompt.shape

    # 后续迭代：缓存有内容 → 只喂最后一个 token
    later = model.prepare_inputs_for_generation(
        prompt, past_key_values=filled, is_first_iteration=False
    )
    assert later["input_ids"].shape == (1, 1)

    # 无缓存：无论如何都喂完整输入
    none_case = model.prepare_inputs_for_generation(prompt, past_key_values=None)
    assert none_case["input_ids"].shape == prompt.shape


def test_cache_has_content_distinguishes_empty_cache():
    """空 Cache 必须与 None 一样被视为「无内容」。"""
    from transformers.cache_utils import DynamicCache

    assert GPTForCausalLM._cache_has_content(None) is False
    assert GPTForCausalLM._cache_has_content(()) is False
    assert GPTForCausalLM._cache_has_content(DynamicCache()) is False

    k = torch.randn(1, 2, 3, 8)
    filled = DynamicCache()
    filled.update(k, k, 0)
    assert GPTForCausalLM._cache_has_content(filled) is True


def test_cache_to_legacy_handles_both_formats():
    from transformers.cache_utils import DynamicCache

    assert GPTForCausalLM._cache_to_legacy(None) is None
    assert GPTForCausalLM._cache_to_legacy(()) is None
    assert GPTForCausalLM._cache_to_legacy(DynamicCache()) is None

    k, v = torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8)
    c = DynamicCache()
    c.update(k, v, 0)
    legacy = GPTForCausalLM._cache_to_legacy(c)
    assert legacy is not None and len(legacy) == 1
    assert torch.equal(legacy[0][0], k) and torch.equal(legacy[0][1], v)

    # legacy tuple 原样返回
    t = ((k, v),)
    assert GPTForCausalLM._cache_to_legacy(t) == t
