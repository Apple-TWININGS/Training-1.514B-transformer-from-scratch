"""Checkpoint 保存与定性生成。

为什么会有这个功能
------------------
早先 `research/runner.py` **什么都不存** —— 研究用的 run 训完就把模型丢了，
只留数字。于是没法回答「char 模型和 bpe-32000 模型写出来的东西有什么不同」，
而定性例子是分词论文的标配，也是「字符组合能力」这个主张最直接的证据。

这个文件守住三件事：
1. 默认**不存**（L 档 18 个 checkpoint 是 8 GB，不该悄悄产生）；
2. 要求存的时候，存下来的东西**能被重新加载并解码**（否则等于没存）；
3. 没有 checkpoint 时，定性报告必须**明确说「回答不了」**，而不是输出一张空表。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402
import torch  # noqa: E402

from research import runner as R  # noqa: E402
from research.runner import DEFAULTS, deep_merge  # noqa: E402


def _tiny_cfg(**over) -> dict:
    """最小可跑配置：4 步、2 层、64 维，探针关掉（省掉构造开销）。"""
    base = {
        "model": {"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 64},
        "train": {"steps": 4, "batch": 2, "warmup_steps": 2, "eval_every": 4},
        "data": {"corpus": "docs/reports/training_data.txt", "tokenizer": "char", "seq_len": 64,
                 "eval_windows": 2, "probes": False},
    }
    return deep_merge(deep_merge(DEFAULTS, base), over)


def test_no_checkpoint_by_default(tmp_path, monkeypatch):
    """默认**不存** —— 悄悄产生 8 GB 文件是不可接受的默认行为。"""
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    res = R.run_one(_tiny_cfg(), 0)
    assert res["checkpoint"] is None
    assert not (tmp_path / "checkpoints").exists(), "默认不该建 checkpoints 目录"


def test_checkpoint_is_saved_for_requested_seed_only(tmp_path, monkeypatch):
    """只有被点名的 seed 才存。"""
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    cfg = _tiny_cfg(data={"save_checkpoint_seeds": [1]})
    assert R.run_one(cfg, 0)["checkpoint"] is None, "seed 0 没被点名，不该存"
    r1 = R.run_one(cfg, 1)
    assert r1["checkpoint"] is not None
    assert pathlib.Path(r1["checkpoint"]).is_file()


def test_saved_checkpoint_reloads_and_decodes(tmp_path, monkeypatch):
    """**核心**：存下来的必须能重新加载、并且能真的生成出**非空文字**。

    只断言「文件存在」是不够的 —— 一个保存了错误 config（比如词表大小不对）
    的 checkpoint 同样会让文件存在，而它在生成时才会崩。

    ⚠️ 这个测试**自己**曾经是那个 bug 的共犯。早先它写的是：

        bundle = build_from_spec(meta["tokenizer_name"], train_text="占位", ...)
        text = bundle.decode(out[0].tolist()[len(ids):])
        assert isinstance(text, str)                 # ← 空串也是 str

    两处都错：分词器是用两个字的占位文本**重建**的（char 的词表就是字符集，
    于是词表只有 3），而断言是 `isinstance(text, str)` —— 空串永远通过。
    于是「解码出空串」这件事在测试里被认证为正常，生产代码跟着错了一整夜。
    现在：分词器走 `load_tokenizer`（与训练同源），断言解码结果**非空**。
    """
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    cfg = _tiny_cfg(data={"save_checkpoint_seeds": [0]})
    res = R.run_one(cfg, 0)

    raw = torch.load(res["checkpoint"], map_location="cpu", weights_only=False)
    assert set(raw) == {"model", "config", "meta"}, f"checkpoint 字段：{sorted(raw)}"

    from models.gpt import GPT, GPTConfig
    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"])       # 形状对不上会在这里炸
    model.eval()

    from research.qualitative import load_tokenizer
    corpus = PROJECT / cfg["data"]["corpus"]
    bundle, src = load_tokenizer(corpus, raw["meta"])
    assert bundle.vocab_size == raw["config"]["vocab_size"], (
        f"分词器词表 {bundle.vocab_size} 与模型词表 {raw['config']['vocab_size']} 不一致"
        f"（来源：{src}）"
    )
    ids = bundle.encode("测试")
    assert ids, "分词器编码不出东西"
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=16, use_kv_cache=True,
                             sample=True, temperature=1.0, top_k=0)
    new_ids = out[0].tolist()
    assert new_ids, "没有生成任何新 token"
    text = bundle.decode(new_ids)
    assert text, (
        f"解码出**空串**（分词器来源：{src}；新 token {new_ids[:8]}）。\n"
        f"这正是那个「报告里每行都是 0 字」的故障：分词器与训练时不是同一个，"
        f"任何 id 都解码成空串。"
    )


def test_checkpoint_meta_carries_what_generation_needs(tmp_path, monkeypatch):
    """meta 必须带齐**重建分词器**所需的信息，否则定性生成没法跑。

    重建分词器的缓存键是「分词器名 + vocab_pad」。缺少任何一个，
    生成时就会**静默拿到另一个分词器**（补齐过词表的与没补齐的是两个缓存条目），
    于是输出与训练时不是同一个词表 —— 而生成结果看起来完全正常。
    """
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    cfg = _tiny_cfg(data={"save_checkpoint_seeds": [0], "vocab_pad": 32000})
    res = R.run_one(cfg, 0)
    meta = torch.load(res["checkpoint"], map_location="cpu",
                      weights_only=False)["meta"]
    for k in ("run_id", "variant", "seed", "tokenizer_name", "vocab_pad",
              "corpus", "val_bpb"):
        assert k in meta, f"meta 缺 {k}"
    assert meta["tokenizer_name"].endswith("pad32000"), (
        f"分词器名没带补齐后缀：{meta['tokenizer_name']} —— "
        f"生成时会拿到**没补齐**的那个缓存条目"
    )
    assert meta["vocab_pad"] == 32000


def test_qualitative_says_it_cannot_answer_without_checkpoints(tmp_path):
    """没有 checkpoint 时，定性报告必须说「回答不了」，而不是输出空表。"""
    from research.jsonl import append_jsonl
    from research.qualitative import generate_table

    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"run_id": "a", "variant": "char", "val_bpb": 2.0, "seed": 0,
                     "checkpoint": None, "vocab_size": 32000, "probe_bpb": {}})
    text = generate_table(p, tmp_path / "corpus")
    assert "没有 checkpoint" in text
    assert "回答不了" in text, "必须写明是回答不了，而不是没问题"
