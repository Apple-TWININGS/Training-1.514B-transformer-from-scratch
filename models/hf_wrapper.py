"""``models/hf_wrapper.py`` — 把从零实现的 GPT 包成 HuggingFace ``PreTrainedModel``

为什么需要这一层
----------------
要让他人能**用标准工具链直接评测**我们的模型，有两条硬性要求（也是通用最佳实践）：

1. 模型必须用 **HuggingFace Transformers** 实现，而不是只有自研脚本能跑；
2. 模型必须提供一个**无需额外微调即可给序列打分**的接口（对数似然）。

手写的 ``models/gpt.py`` 两条都不满足。这一层同时带来一个附加收益：
产物可以用 ``AutoModelForCausalLM.from_pretrained(...)`` 一行加载，
任何审稿人都能直接跑——这比"请先读我的 README 再跑我的脚本"强得多。

设计取舍
--------
- **不复制模型代码**：本模块只做适配，真正的计算仍走 ``models/gpt.py``。
  复制一份就会像那个仓库里说的一样发散（见 ``blocksparse-attn`` 的教训）。
- **缓存格式照 HF 的 ``Cache`` 走**：transformers 5.x 的 ``generate`` 传进来的是
  ``DynamicCache``，本类在 ``forward`` 里把它转成「每层 ``(k, v)`` 的 tuple」再交给
  原生 ``models/gpt.py``，所以 ``_supports_cache_class`` 是 ``True``。
- **似然打分是一等公民**：:func:`score_text` 直接返回对数似然 / 每 token /
  **BPB**（每字节比特数），因为最小对（minimal pair）评测靠比较两个
  候选句的对数似然，而 BPB 才是跨分词器可比的那个。

用法::

    from models.hf_wrapper import GPTForCausalLM, GPTLMConfig

    cfg = GPTLMConfig(vocab_size=6000, n_layer=12, n_head=12, n_embd=768)
    model = GPTForCausalLM(cfg)

    # 似然打分（零样本评测要求的接口）
    from models.hf_wrapper import score_text
    out = score_text(model, tokenizer_bundle, "清华大学计算机系")
    print(out["bpb"], out["sum_logprob"])

    # 与 HF 生态互操作
    model.save_pretrained("ckpt/hf")
    GPTForCausalLM.from_pretrained("ckpt/hf")
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import torch
import torch.nn.functional as F

from models.gpt import GPT, GPTConfig

try:  # pragma: no cover - 取决于环境
    from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast

    _HF_AVAILABLE = True
except ImportError:  # pragma: no cover
    _HF_AVAILABLE = False

    class PretrainedConfig:  # type: ignore[no-redef]
        """transformers 不可用时的占位，保证本模块可被导入与静态检查。"""

    class PreTrainedModel:  # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            raise ImportError("需要 transformers：pip install transformers")

    class GenerationMixin:  # type: ignore[no-redef]
        pass

    class CausalLMOutputWithPast(dict):  # type: ignore[no-redef]
        pass


__all__ = [
    "GPTForCausalLM",
    "GPTLMConfig",
    "from_native",
    "score_text",
    "score_texts",
]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
class GPTLMConfig(PretrainedConfig):
    """对应 ``models.gpt.GPTConfig`` 的 HF 配置。

    字段名刻意与 GPT-2 保持一致（``n_layer`` / ``n_head`` / ``n_embd`` / ``n_positions``），
    这样 HF 的通用工具（参数量统计、生成配置、sharding）能直接复用。
    """

    model_type = "scratch_gpt"

    # 与官方 GPT-2 完全一致的字段别名映射。HF 生态（尤其 GenerationMixin 构造缓存、
    # 以及各种通用工具）会按 `num_hidden_layers` / `hidden_size` 等名字访问配置；
    # 只提供 n_layer/n_embd 的话，`model.generate()` 会直接报
    # `AttributeError: 'GPTLMConfig' object has no attribute 'num_hidden_layers'`。
    # 用 attribute_map 而不是额外 setattr，是为了让两个名字始终指向同一个值、不会失同步。
    attribute_map = {
        "hidden_size": "n_embd",
        "max_position_embeddings": "n_positions",
        "num_attention_heads": "n_head",
        "num_hidden_layers": "n_layer",
    }

    def __init__(
        self,
        vocab_size: int = 6000,
        n_layer: int = 12,
        n_head: int = 12,
        n_embd: int = 768,
        n_positions: int = 1024,
        dropout: float = 0.0,
        tie_word_embeddings: bool = True,
        **kwargs: Any,
    ):
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.n_positions = n_positions
        self.dropout = dropout
        # 这两个没有别的名字可映射，直接给 HF 期望的规范名
        self.head_dim = n_embd // n_head
        self.hidden_act = "gelu"
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def to_native(self) -> GPTConfig:
        """转成本项目的原生配置。"""
        return GPTConfig(
            vocab_size=self.vocab_size,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            block_size=self.n_positions,
            dropout=self.dropout,
        )

    @classmethod
    def from_native(cls, cfg: GPTConfig, **kwargs: Any) -> "GPTLMConfig":
        d = asdict(cfg)
        return cls(
            vocab_size=d["vocab_size"],
            n_layer=d["n_layer"],
            n_head=d["n_head"],
            n_embd=d["n_embd"],
            n_positions=d["block_size"],
            dropout=d["dropout"],
            **kwargs,
        )

    @classmethod
    def from_native_gpt(cls, model: GPT, **kwargs: Any) -> "GPTLMConfig":
        return cls.from_native(model.config, **kwargs)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
class GPTForCausalLM(PreTrainedModel, GenerationMixin):
    """包装 ``models.gpt.GPT`` 的因果语言模型。

    ``forward`` 返回 HF 标准的 :class:`CausalLMOutputWithPast`，因此可以直接
    ``model.generate(...)``、可以被 HF 的训练器/评测管线调用。

    ⚠️ 必须**显式**继承 ``GenerationMixin``：transformers 5.x 的 ``PreTrainedModel``
    不再自带它（MRO 里没有），否则 ``model.generate`` 会直接
    ``AttributeError: no attribute 'generate'``。
    """

    config_class = GPTLMConfig
    base_model_prefix = "gpt"
    # 声明支持 transformers 5.x 的 ``Cache`` 类：``generate`` 传的是 ``DynamicCache``，
    # ``forward`` 会把它转成「每层 (k, v) 的 tuple」再交给原生 GPT。
    _supports_cache_class = True
    _supports_static_cache = False
    _supports_sdpa = True
    # ⚠️ transformers 5.x 要求这里是 **dict**（`保存键 -> 源键`），不再是 4.x 的 list。
    # 传 list 会在 save_pretrained 里炸：`'list' object has no attribute 'keys'`。
    # 另外注意不要 `self.lm_head = self.gpt.lm_head` —— named_modules() 会去重，
    # 结果是 state_dict 里压根没有 `lm_head.weight` 这个键。让 lm_head 只存在于
    # gpt 内部、通过 get_output_embeddings() 暴露，路径才稳定。
    _tied_weights_keys = {"gpt.lm_head.weight": "gpt.transformer.wte.weight"}

    def __init__(self, config: GPTLMConfig):
        super().__init__(config)
        self.config = config
        self.gpt = GPT(config.to_native())
        # 权重绑定已在 GPT.__init__ 内完成（wte 与 lm_head 共享同一张量）
        #
        # ⚠️ 必须调用 post_init()。transformers 5.x 把 `all_tied_weights_keys`、
        # `_keep_in_fp32_modules`、并行 plan 等的设置放在 PreTrainedModel.post_init()
        # 里（不是 __init__）。漏掉这一步，构造能成功，但 from_pretrained 会在
        # `missing_keys - self.all_tied_weights_keys.keys()` 处报
        # `'GPTForCausalLM' object has no attribute 'all_tied_weights_keys'`。
        # 我们的 _init_weights 是空操作（初始化已在原生 GPT 里做过），故重复调用安全。
        self.post_init()

    # ---- 与 HF 约定的少量钩子 ----
    def get_input_embeddings(self):
        return self.gpt.transformer.wte

    def set_input_embeddings(self, value):
        self.gpt.transformer.wte = value
        self.gpt.lm_head.weight = value.weight

    def get_output_embeddings(self):
        return self.gpt.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.gpt.lm_head = new_embeddings

    # ---- 缓存格式适配 ----
    # transformers 5.x 的 generate 传的是 Cache 对象（如 DynamicCache），
    # 而原生 GPT 用「每层 (k, v) 的 tuple」这一 legacy 格式。
    # 注意 5.x **删掉了** `Cache.to_legacy_cache()`，只能通过 `.layers` 读、通过
    # `update(k, v, layer_idx)` 写。
    @staticmethod
    def _cache_has_content(past_key_values) -> bool:
        """缓存里是否真的已经有内容（空 Cache ≠ None，必须区分）。"""
        if past_key_values is None:
            return False
        if isinstance(past_key_values, (tuple, list)):
            return len(past_key_values) > 0
        return bool(getattr(past_key_values, "layers", None))

    @classmethod
    def _cache_to_legacy(cls, past_key_values):
        """Cache 对象 → 原生 GPT 需要的 legacy tuple；空缓存返回 None。"""
        if past_key_values is None:
            return None
        if isinstance(past_key_values, (tuple, list)):
            # 空 tuple/list 与 None 同义：都表示「还没有缓存」
            return tuple(past_key_values) if len(past_key_values) > 0 else None
        layers = getattr(past_key_values, "layers", None) or []
        pairs = []
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None or v is None:
                return None
            pairs.append((k, v))
        return tuple(pairs) if pairs else None

    # ---- 前向 ----
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """因果语言模型前向。

        Args:
            input_ids: ``(B, T)`` 的 token id
            attention_mask: 接受但当前**不使用**（我们的实现是因果掩码，
                不做 padding mask）。传非全 1 的 mask 会抛错，避免静默给出错误结果。
            past_key_values: 既接受 HF 的 Cache 对象，也接受原生 ``(k, v)`` tuple
            labels: ``(B, T)``，给了就计算交叉熵损失（已做 shift）
            use_cache: 是否返回/续写缓存
        """
        if input_ids is None:
            raise ValueError("input_ids 不能为空")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise NotImplementedError(
                "本实现不支持 padding mask（attention_mask 非全 1）。"
                "若需要，请在 data 层做定长打包（packing）而不是 padding。"
            )

        legacy_past = self._cache_to_legacy(past_key_values)
        logits, presents = self.gpt(input_ids, legacy_past)

        loss = None
        if labels is not None:
            # 标准 shift：位置 i 的 logits 预测位置 i+1
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        # 输出缓存：调用方给的是 Cache 就原地写回 Cache，保持格式一致
        out_past = None
        if use_cache is None or use_cache:
            if past_key_values is not None and hasattr(past_key_values, "update"):
                # ⚠️ 只写回**新增的那一段**。
                # models/gpt.py 返回的是**累积**缓存（长度 = 历史 + 本次），而
                # DynamicCache.update() 是追加语义。把整个累积张量再 update 一次，
                # 位置会被重复计算、缓存长度翻倍 —— 生成结果随之偏离，但**不报错**。
                # 这个 bug 由 test_generate_matches_manual_greedy_decode 抓到。
                T = input_ids.size(1)
                for i, (k, v) in enumerate(presents):
                    past_key_values.update(k[:, :, -T:, :], v[:, :, -T:, :], i)
                out_past = past_key_values
            else:
                out_past = presents

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=out_past,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, is_first_iteration: bool = False, **kwargs
    ):
        """生成时决定每一步喂什么。

        ⚠️ **必须用官方的 ``is_first_iteration``，不能靠"缓存是否非空"判断。**

        实测（插桩 transformers 5.5.3）：生成的**第一次迭代**里，
        ``prepare_inputs_for_generation`` 收到的 ``past_key_values`` 是一个
        **已经初始化过的** ``DynamicCache``（``.layers`` 非空），而不是空的。
        若据此截断输入，prefill 只会喂提示词的**最后一个 token** —— 模型从错误的
        上下文开始生成，结果偏离正确值但**完全不报错**。这个坑由
        ``test_generate_matches_manual_greedy_decode`` 抓到（首个 token 就不同）。
        """
        if not is_first_iteration and self._cache_has_content(past_key_values):
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": True,
        }

    def _init_weights(self, module):
        """HF 加载时会调用。我们已有自己的初始化，故保持原样。"""
        return

    def can_generate(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# 构造辅助
# ---------------------------------------------------------------------------
def from_native(model: GPT) -> GPTForCausalLM:
    """把一个已训练好的原生 ``GPT`` 转成 HF 模型（**共享权重，不复制**）。

    用途：训练脚本仍用原生实现（快、可控），需要导出/评测时包一层即可。
    """
    hf = GPTForCausalLM(GPTLMConfig.from_native(model.config))
    hf.gpt.load_state_dict(model.state_dict())
    return hf


# ---------------------------------------------------------------------------
# 似然打分（零样本评测要求的接口）
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_text(
    model: GPTForCausalLM,
    tokenizer,
    text: str,
    *,
    device: str | torch.device | None = None,
    max_tokens: int | None = None,
) -> dict:
    """对一段文本计算对数似然与 BPB。

    最小对评测（如 BLiMP 式的中文对应任务）靠比较两个候选句的似然来判对错，
    因此本函数返回**总对数似然**；同时返回每 token 与每字节版本，
    后者才跨分词器可比。

    Args:
        model: :class:`GPTForCausalLM`
        tokenizer: ``data.tokenizers.TokenizerBundle``（需提供 ``encode`` /
            ``byte_lengths``）
        text: 待打分文本
        device: 默认取模型参数所在设备
        max_tokens: 截断长度（超过 block_size 时必须处理）

    Returns:
        dict，含 ``n_tokens`` / ``n_bytes`` / ``n_oov`` / ``sum_logprob`` /
        ``mean_logprob`` / ``bpb``

    ⚠️ ``n_oov`` 必须检查。落在 ``<unk>`` 或特殊 token 上的目标其字节长度为 0，
    此时 ``bpb`` 会退化成 ``nan`` 或被系统性压低 —— 静默接受这种分数会让跨分词器
    比较悄悄失真。本函数如实返回 ``n_oov``，由调用方决定是否丢弃该样本。
    """
    device = device or next(model.parameters()).device
    ids_list = tokenizer.encode(text)
    if max_tokens is not None:
        ids_list = ids_list[:max_tokens]
    if len(ids_list) < 2:
        return {
            "n_tokens": len(ids_list), "n_bytes": 0, "n_oov": 0,
            "sum_logprob": 0.0, "mean_logprob": 0.0, "bpb": float("nan"),
        }

    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    logits, _ = model.gpt(ids)
    # 位置 i 的 logits 预测位置 i+1
    logprobs = F.log_softmax(logits[0, :-1, :].float(), dim=-1)
    targets = ids[0, 1:]
    token_logprobs = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    total = float(token_logprobs.sum())
    n_tok = int(targets.numel())
    byte_of = tokenizer.byte_lengths()[targets.cpu()]
    n_bytes = int(byte_of.sum())
    n_oov = int((byte_of == 0).sum())
    bpb = (-total / math.log(2)) / n_bytes if n_bytes > 0 else float("nan")

    return {
        "n_tokens": n_tok,
        "n_bytes": n_bytes,
        "n_oov": n_oov,
        "sum_logprob": total,
        "mean_logprob": total / n_tok,
        "bpb": bpb,
    }


@torch.no_grad()
def score_texts(
    model: GPTForCausalLM,
    tokenizer,
    texts: list[str],
    *,
    device: str | torch.device | None = None,
) -> list[dict]:
    """批量版本。``model`` 必须已 ``eval()``。"""
    model.eval()
    return [score_text(model, tokenizer, t, device=device) for t in texts]


def minimal_pair_accuracy(
    model: GPTForCausalLM,
    tokenizer,
    pairs: list[tuple[str, str]],
    *,
    device: str | torch.device | None = None,
    normalize: str = "sum",
) -> float:
    """最小对准确率：给两个候选句，模型给哪个更高似然。

    这是 BLiMP 式评测的标准形式。``normalize`` 控制比较依据：

    - ``"sum"``：总对数似然（句子越长通常越低，原版 BLiMP 用这种）
    - ``"mean"``：每 token 平均
    - ``"bpb"``：**每字节** —— 本项目的默认选择，因为它在跨分词器时唯一可比
    """
    if normalize not in ("sum", "mean", "bpb"):
        raise ValueError(f"normalize 只能是 sum/mean/bpb，收到 {normalize!r}")
    key = {"sum": "sum_logprob", "mean": "mean_logprob", "bpb": "bpb"}[normalize]

    correct = 0
    scored = 0
    skipped = 0
    for good, bad in pairs:
        g = score_text(model, tokenizer, good, device=device)
        b = score_text(model, tokenizer, bad, device=device)
        # 含 OOV 的候选无法给出可信的每字节分数 —— 丢弃而不是让它悄悄压低准确率
        if normalize == "bpb" and (g["n_bytes"] == 0 or b["n_bytes"] == 0):
            skipped += 1
            continue
        if g["n_oov"] > 0 or b["n_oov"] > 0:
            skipped += 1
            continue
        scored += 1
        # bpb 越低越好，对数似然越高越好
        if normalize == "bpb":
            correct += int(g[key] < b[key])
        else:
            correct += int(g[key] > b[key])
    if skipped:
        import warnings

        warnings.warn(
            f"minimal_pair_accuracy: {skipped}/{len(pairs)} 对因含 OOV 被跳过"
            f"（分词器词表未覆盖），准确率基于剩余 {scored} 对。",
            stacklevel=2,
        )
    return correct / max(1, scored) if scored else float("nan")
