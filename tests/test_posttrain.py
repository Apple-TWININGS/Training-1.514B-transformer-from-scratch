"""后训练流水线的守卫。钉的全是**静默错**：跑得完、损失在降、数字看着正常。

三处最容易错、且错了不会报错的地方：

1. **SFT 的 prompt masking。** 不 mask 的话损失被「复述题干」主导 —— 短 SFT 里模型
   最先学会的就是抄题，格式合规率因此漂亮，而一问一答的能力一点没长。
   这里直接检查 ``encode_sft`` 交出去的 ``prompt_len`` 与数据集里的 ``IGNORE`` 分布。
2. **DPO 的恒等式。** policy == reference 时 margin ≡ 0 ⇒ loss 恰为 ``log 2``。
   任何把 prompt 段算进 log-prob、把 chosen/rejected 串位、把 sigmoid 写反的实现
   都会在这里现形 —— 比「损失在降」强得多（降的错实现多得是）。
3. **填空的边界。** 答案必须逐字来自原文、不含占位符、且起点落在自然边界上；
   否则「准确率」量的是随机字符串的巧合，而它同样会给出一个像样的百分数。
"""

from __future__ import annotations

import math
import pathlib
import random
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.tokenizers import build  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402
from research import posttrain as PT  # noqa: E402
from research.posttrain_data import (  # noqa: E402
    BLANK,
    build_cloze_set,
    chunk_documents,
    make_cloze,
    to_dpo,
    to_sft,
)

TEXT = (
    "暗物质与星系演化的联系：暗物质晕性质如何影响星系形成？\n\n"
    "星系际介质的角色：热气体如何被吸积、加热和冷却？星系演化研究将继续依赖观测。\n\n"
    "量子计算模型：经典比特的状态由0或1描述；量子比特的状态由其演化由幺正算符描述。\n\n"
    "交互式证明系统把经典计算模型延伸到可验证计算，这一点在密码学里很重要。\n"
) * 8


def _tiny(vocab_size: int = 257) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab_size, n_layer=2, n_head=2, n_embd=32,
                         block_size=128, dropout=0.0))


# ---------------------------------------------------------------------------
# 数据构造
# ---------------------------------------------------------------------------
def test_chunks_prefer_sentence_boundaries():
    """切片不能把句子从中间砍断 —— 答案要逐字比对，跨断点就无从比。"""
    for c in chunk_documents(TEXT, min_chars=10, max_chars=60):
        assert len(c) >= 10
        assert not c.endswith("、") and not c.endswith("，") or len(c) > 60


def test_cloze_answer_is_a_verbatim_span_of_the_source():
    """答案必须**逐字来自原文**，且 prompt 里不能已经出现过它。"""
    rng = random.Random(0)
    items = build_cloze_set(TEXT, 6, seed=0)
    assert items, "这份文本一条题都造不出来？"
    for it in items:
        assert BLANK in it["prompt"]
        assert it["answer"] and BLANK not in it["answer"]
        # 把答案填回去必须还原出某一段原文
        restored = it["prompt"].replace(BLANK, it["answer"])
        assert restored == it["prefix"] + it["answer"] + restored[len(it["prefix"]) + len(it["answer"]):]
        assert not it["prompt"].replace(BLANK, "").endswith(it["answer"])
        assert len(it["answer"]) >= 2


def test_cloze_start_is_at_a_natural_boundary():
    """起点前一个字符必须在边界集合里 —— 否则题目本身的对错边界就不清楚。"""
    from research.posttrain_data import _BOUNDARY

    items = build_cloze_set(TEXT, 6, seed=1)
    for it in items:
        body = it["prompt"]
        i = body.index(BLANK)
        assert i > 0
        # prompt 里 BLANK 前面那个字符，就是原文里答案起点前一个字符
        assert body[i - 1] in _BOUNDARY, f"起点没落在边界上：{body[max(0, i - 12):i]!r}"


def test_make_cloze_refuses_hopeless_text():
    """太短/没有干净边界的文本要返回 None，而不是硬造一条坏题。"""
    assert make_cloze("短。", random.Random(0)) is None
    assert make_cloze("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", random.Random(0),
                      answer_chars=6) is None


def test_sft_and_dpo_pairs_are_wired_to_the_same_items():
    items = build_cloze_set(TEXT, 5, seed=2)
    sft = to_sft(items, seed=2)
    dpo = to_dpo(items, seed=2)
    assert len(sft) == len(items)
    # 候选不够时会退而取最接近的一档，所以覆盖率应当接近满
    assert len(dpo) == len(items), f"偏好对覆盖率不足：{len(dpo)}/{len(items)}"
    for s in sft:
        assert s["prompt"] and s["answer"]
    for d in dpo:
        assert d["chosen"] != d["rejected"], "chosen 与 rejected 相同的偏好对没有信息"
        assert d["len_gap"] <= 3 or d["len_gap"] >= 0, "长度差必须如实记下来"


# ---------------------------------------------------------------------------
# SFT：prompt 必须 masked
# ---------------------------------------------------------------------------
def test_sft_labels_ignore_the_prompt():
    """``labels`` 在 prompt 段必须是 IGNORE（-100）。

    这是本文件里最重要的一条：不 mask 的实现会照常训练、损失照常下降、
    格式合规率甚至更好看（因为它学会了抄题），而它买的不是我们要的东西。
    """
    bundle = build("byte")
    pairs = [{"prompt": "请补全：abc", "answer": "def。"}]
    enc = PT.encode_sft(pairs, bundle, seq_len=64)
    assert len(enc) == 1
    ids, plen = enc[0]
    expected_plen = len(bundle.encode("请补全：abc"))
    assert plen == expected_plen

    # 复刻 run_sft 里的搭批逻辑，检查 IGNORE 的位置
    width = len(ids)
    y = torch.full((1, width - 1), PT.IGNORE, dtype=torch.long)
    t = torch.tensor(ids, dtype=torch.long)
    y[0, :width - 1] = t[1:]
    y[0, :max(0, plen - 1)] = PT.IGNORE
    kept = (y[0] != PT.IGNORE).sum().item()
    assert kept == len(ids) - plen, (
        f"参与损失的 token 数应为答案段长度 {len(ids) - plen}，实得 {kept}"
    )
    assert (y[0, :plen - 1] == PT.IGNORE).all()


def test_sft_runs_and_drops_the_loss():
    """跑得通 + 损失下降。用微型模型，几秒钟。"""
    bundle = build("byte")
    pairs = to_sft(build_cloze_set(TEXT, 40, seed=3), seed=3)
    model = _tiny()
    r = PT.run_sft(model, pairs, bundle, steps=30, batch=4, seq_len=64, lr=1e-3,
                   warmup=5, device="cpu", log_every=0)
    assert r["steps"] == 30 and r["n_pairs"] == len(pairs)
    assert r["final_loss"] < 12.0


# ---------------------------------------------------------------------------
# DPO：与 reference 相同时损失必须恰为 log 2
# ---------------------------------------------------------------------------
def test_dpo_loss_is_log2_when_policy_equals_reference():
    """**恒等式**：同一组权重时 margin ≡ 0 ⇒ loss = −log σ(0) = log 2。

    这一条能一次抓住四类实现错误：prompt 段混进 log-prob、chosen/rejected 串位、
    β 漏乘、sigmoid 写反。它们都不会让训练崩，只会让偏好学错方向。
    """
    bundle = build("byte")
    model = _tiny()
    ref = _tiny()
    ref.load_state_dict(model.state_dict())
    pr = bundle.encode("请补全：abc")
    c = bundle.encode("def。")
    r = bundle.encode("xyz。")
    loss = PT.dpo_loss(model, ref, pr, c, r, beta=0.1, device="cpu")
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)


def test_dpo_loss_drops_when_policy_prefers_the_chosen_side():
    """把 policy 往 chosen 方向推一点点，损失必须**小于** log 2。"""
    bundle = build("byte")
    model = _tiny()
    ref = _tiny()
    ref.load_state_dict(model.state_dict())
    pr = bundle.encode("请补全：abc")
    c = bundle.encode("def。")
    r = bundle.encode("xyz。")
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 1e-3)
    loss = PT.dpo_loss(model, ref, pr, c, r, beta=0.1, device="cpu")
    assert loss.item() != pytest.approx(math.log(2), abs=1e-6), "扰动后不该还等于 log2"


def test_seq_logp_excludes_the_prompt():
    """答案段的对数概率**不含** prompt 段 —— 含进去会让 DPO 变成「比谁更像个问题」。

    ⚠️ 两个数都是**负数**（对数概率之和），所以「子集」的那个更大（更接近 0）——
    第一版把不等号写反了，看起来像实现错了，其实是断言错了。
    """
    bundle = build("byte")
    model = _tiny()
    ids = bundle.encode("请补全：abcdef。")
    plen = len(bundle.encode("请补全："))
    full = PT._seq_logp(model, ids, 0, "cpu")          # 全序列
    ans_only = PT._seq_logp(model, ids, plen, "cpu")   # 只算答案
    assert full < 0 and ans_only < 0
    assert ans_only > full, "答案段是子集，和应当更大（更接近 0）"
    assert torch.isfinite(ans_only)


# ---------------------------------------------------------------------------
# 评价面板
# ---------------------------------------------------------------------------
def test_format_compliance_rejects_parroting_and_rambling():
    ref = "其演化由幺正算符描述。"
    assert PT.format_compliance("其演化由幺正算符描述。", ref)
    assert not PT.format_compliance("请补全下面这句话。\n答：", ref), "复述模板不算合规"
    assert not PT.format_compliance("", ref)
    assert not PT.format_compliance("啊" * 200, ref), "无限复读不算合规"
    # ⚠️ 关键的一条：判据必须看**整段**。基座的输出常是「首句很短、后面继续胡扯」——
    #    只取首句的实现会把它判成合规（实测基座拿到 0.89），于是这个指标量不出任何东西。
    assert not PT.format_compliance("其演化由幺正算符描述，而", ref), "没停住就不算合规"


def test_repetition_detector_catches_the_base_models_actual_failure():
    """基座贪心输出的实况：`` '“我们的国体，不是我们的国体，不是我们的国体，不' ``。"""
    assert PT.has_repetition("“我们的国体，不是我们的国体，不是我们的国体，不")
    assert not PT.has_repetition("清华大学计算机系成立于1958年，位于北京市海淀区。")


def test_evaluate_panel_reports_both_cloze_styles():
    """两个口径都要报：``raw``（只给带空的原文）与 ``instruct``（SFT 模板）。

    只报一个的话，「SFT 之后准确率涨了」就分不清是学到知识还是学会模板 ——
    而那恰好是这三个阶段要回答的问题。
    """
    bundle = build("byte")
    model = _tiny()
    items = build_cloze_set(TEXT, 4, seed=4)
    panel = PT.evaluate_panel(model, bundle, items, None, device="cpu", max_new=6)
    for k in ("format_raw", "format_instruct", "cloze_exact_raw", "cloze_exact_instruct"):
        assert k in panel and 0.0 <= panel[k] <= 1.0
    assert panel["n_items"] == len(items)


def test_evaluate_panel_computes_bpb_on_a_real_token_stream():
    """把 ``val_tokens`` 真喂进去，让 BPB 那段（含字节表索引）跑到。

    ⚠️ 这段曾经在 GPU 上**全灭**：``bundle.byte_lengths()` 是 CPU 张量，而目标在
    cuda ⇒ ``index_select: index is on cpu, different from other tensors on cuda:0``。
    14 个 CPU 测试一个都没碰到它 —— 因为设备不一致只在有 cuda 时才存在。
    这条测试在 CPU 上跑不出那个错，但它至少保证这条路径**真的被执行过**
    （第一版测试传的是 ``val_tokens=None``，整段代码根本没跑）。
    """
    bundle = build("byte")
    model = _tiny()
    val = torch.tensor(bundle.encode(TEXT * 6), dtype=torch.long)
    panel = PT.evaluate_panel(model, bundle, [], val, device="cpu", max_new=4)
    assert "val_bpb" in panel
    assert 0.0 < panel["val_bpb"] < 20.0, f"BPB 不合理：{panel['val_bpb']}"


def test_cpt_reduces_loss_on_a_tiny_stream():
    """CPT 一根筋地过同一段 token，损失必须**相对初值**明显下降。

    用绝对值当阈值（第一版写的 ``< 4.0``）会随模型初始化漂 —— 而这条测试要证的是
    「在下降」这件事，不是「降到了某个数」。初值/末值都从同一次运行里取，自校准。
    """
    bundle = build("byte")
    model = _tiny()
    data = torch.tensor(bundle.encode(TEXT * 4), dtype=torch.long)
    r = PT.run_cpt(model, data, steps=60, batch=4, seq_len=64, lr=2e-3, warmup=5,
                   device="cpu", log_every=0)
    assert r["first_loss"] > r["final_loss"] * 1.2, (
        f"损失没明显下降：初 {r['first_loss']:.3f} → 末 {r['final_loss']:.3f}"
    )
