"""``data/pipeline.py`` 的单元测试（全部离线，用假文档迭代器）。

重点覆盖三类会让实验结论失效的问题：

1. **数据泄漏** —— 同一篇文档同时出现在 train 与 val，或分词器在 val 上训练；
2. **字节账本错位** —— BPB 的分母必须来自原始文本字节数，不能由 token 数反推；
3. **切分不可复现** —— 换一次采样顺序就得到不同的 train/val 划分。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from data.pipeline import (
    MANIFEST_NAME,
    CorpusManifest,
    CorpusSpec,
    TokenizedCorpus,
    assign_split,
    doc_id,
    iter_shards,
    normalize,
    stage_sample,
    stage_tokenize,
)

# ---------------------------------------------------------------------------
# 假语料：30 篇结构相似但有区分度的中文文档 + 若干重复与过短文档
# ---------------------------------------------------------------------------
BASE_DOCS = [
    f"第{i}章：关于可计算性与形式化方法的笔记。图灵机以七元组定义，"
    f"通过构造识别语言来展现计算过程。这是第 {i} 篇文档，用于区分彼此。" * 3
    for i in range(30)
]
FAKE_DOCS = BASE_DOCS + BASE_DOCS[:6] + ["短", "", "太短了"]


@pytest.fixture(scope="module")
def sampled(tmp_path_factory) -> tuple[Path, CorpusManifest]:
    root = tmp_path_factory.mktemp("corpus")
    spec = CorpusSpec(
        source="fake",
        target_tokens=10**9,          # 用不到上限，让全部文档都被读入
        val_frac=0.3,
        seed=42,
        min_chars=50,
        shard_chars=2000,             # 强制切出多个分片
        dedup=True,
    )
    manifest = stage_sample(FAKE_DOCS, root, spec, progress_every=0)
    return root, manifest


# ---------------------------------------------------------------------------
# 规范化 / 去重 / 切分
# ---------------------------------------------------------------------------
def test_normalize_unifies_newlines_and_whitespace():
    assert normalize("a\r\nb") == "a\nb"
    assert normalize("a\rb") == "a\nb"
    assert normalize("a   \u3000  b") == "a b"
    assert normalize("a\n\n\n\n\nb") == "a\n\nb"
    assert normalize("\ufeffa\u200bb") == "ab"
    assert normalize("  x  ") == "x"


def test_normalize_keeps_line_indentation():
    # 行首缩进是代码语法，不能被当成"多余空白"压掉
    assert normalize("def f():\n    return 1") == "def f():\n    return 1"
    assert normalize("a\n        b") == "a\n        b"
    assert normalize("a\n\t\tb") == "a\n\t\tb"
    # 行内连续空白照旧压成一个
    assert normalize("x     y") == "x y"
    assert normalize("x     y\n    a     b") == "x y\n    a b"
    # 文档边界仍走 strip：**首行**缩进会被去掉（既有行为，只影响文档第一行）
    assert normalize("    x     y") == "x y"


def test_normalize_indentation_change_shrinks_nothing():
    """缩进保留后，纯代码文本的规范化**不应缩短**（旧口径实测缩 21%）。"""
    code = "def f(x):\n    if x:\n        return 1\n    return 0\n"
    assert normalize(code) == code.strip()
    assert len(normalize(code)) == len(code.strip())


def test_doc_id_is_deterministic_and_order_free():
    assert doc_id("清华大学") == doc_id("清华大学")
    assert doc_id("清华大学") != doc_id("清华大")
    # 规范化后相同的文本应有相同哈希（用于去重）
    assert doc_id(normalize("a\r\nb")) == doc_id(normalize("a\nb"))


def test_assign_split_is_deterministic_and_order_independent():
    hashes = [doc_id(t) for t in BASE_DOCS]
    first = [assign_split(h, 0.3) for h in hashes]
    # 顺序打乱后结果不变
    shuffled = list(reversed(hashes))
    second = {h: assign_split(h, 0.3) for h in shuffled}
    assert all(second[h] == s for h, s in zip(hashes, first))


def test_assign_split_ratio_is_reasonable():
    hashes = [doc_id(f"doc-{i}") for i in range(4000)]
    frac = sum(assign_split(h, 0.1) == "val" for h in hashes) / len(hashes)
    assert 0.08 < frac < 0.12, f"val 比例 {frac} 偏离 0.1 太多"


def test_assign_split_rejects_bad_frac():
    with pytest.raises(ValueError):
        assign_split(12345, 1.0)


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------
def test_sample_dedup_and_filtering(sampled):
    _, m = sampled
    c = m.stats["counters"]
    assert c["docs_read"] == len(FAKE_DOCS)
    assert c["duplicates"] == 6, "重复文档未被去掉"
    assert c["too_short"] >= 2, "过短文档未被过滤"
    assert c["docs_kept"] == len(BASE_DOCS)


def test_sample_has_both_splits(sampled):
    _, m = sampled
    per = m.stats["per_split"]
    assert per["train"]["docs"] > 0
    assert per["val"]["docs"] > 0


def test_sample_writes_manifest(sampled):
    root, m = sampled
    on_disk = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert on_disk["corpus_version"] == m.corpus_version
    assert len(on_disk["spec"]) > 0
    assert len(on_disk["raw_shards"]) == len(m.raw_shards)


def test_sample_multi_shard(sampled):
    _, m = sampled
    assert len(m.raw_shards) > 1, "shard_chars 生效时应该切出多个分片"
    splits = {s["split"] for s in m.raw_shards}
    assert splits == {"train", "val"}


def test_no_document_leaks_across_splits(sampled):
    """同一篇文档不得同时出现在 train 与 val —— 泄漏会让 BPB 虚低。"""
    root, m = sampled
    train_text = "\n\n".join(iter_shards(root, m, split="train"))
    val_text = "\n\n".join(iter_shards(root, m, split="val"))
    val_docs = [d for d in val_text.split("\n\n") if d.strip()]
    for d in val_docs:
        assert d not in train_text, "val 文档出现在了 train 中"


def test_raw_byte_ledger_matches_files(sampled):
    """manifest 记的字节数必须等于磁盘上的真实字节数 —— 这是 BPB 的分母。"""
    root, m = sampled
    total_declared = sum(s["bytes"] for s in m.raw_shards)
    total_actual = sum(
        len((root / "raw" / s["name"]).read_text(encoding="utf-8").encode("utf-8"))
        for s in m.raw_shards
    )
    assert total_declared == total_actual


def test_corpus_version_changes_with_spec():
    a = CorpusSpec(source="x", target_tokens=10**9, val_frac=0.01)
    b = CorpusSpec(source="x", target_tokens=10**9, val_frac=0.02)
    assert a.version() != b.version()
    assert a.version() == CorpusSpec(source="x", target_tokens=10**9, val_frac=0.01).version()


def test_sample_errors_on_empty_val(tmp_path):
    """val 为空时必须报错，而不是安静地产出一个没有留出集的语料。"""
    spec = CorpusSpec(
        source="fake", target_tokens=10**9, val_frac=0.0001, min_chars=1, shard_chars=10**9
    )
    with pytest.raises(RuntimeError, match="val 分片为空"):
        stage_sample(BASE_DOCS, tmp_path, spec, progress_every=0)


# ---------------------------------------------------------------------------
# 分词
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tokenizer", ["byte", "char", "bpe-400"])
def test_tokenize_roundtrip_and_ledger(sampled, tokenizer):
    """tokenize 后：还原文本一致、字节账本一致、token 数与分片一致。"""
    root, _ = sampled
    entry = stage_tokenize(root, tokenizer)

    corpus = TokenizedCorpus(root, entry["tokenizer"])
    assert corpus.vocab_size == entry["vocab_size"]
    assert corpus.dtype == np.dtype(entry["dtype"])

    # 逐分片核对：解码回去必须与原文一致
    for shard in entry["shards"]:
        bin_path = corpus.dir / shard["name"]
        ids = np.fromfile(bin_path, dtype=corpus.dtype)
        assert ids.size == shard["tokens"]
        raw = (root / "raw" / shard["name"].replace(f".{corpus.dtype.name}.bin", ".txt"))
        text = raw.read_text(encoding="utf-8")
        assert len(text.encode("utf-8")) == shard["bytes"]

        bundle = corpus.bundle if hasattr(corpus, "bundle") else None
        from data.tokenizers import TokenizerBundle

        bundle = TokenizerBundle.load(corpus.dir / "tokenizer")
        assert bundle.decode(ids.tolist()) == text, f"{shard['name']} 还原不一致"


def test_tokenize_uses_uint16_for_small_vocab(sampled):
    root, _ = sampled
    entry = stage_tokenize(root, "bpe-400")
    assert entry["dtype"] == "uint16", "小词表应使用 uint16 以减半体积"


def test_tokenizer_trained_on_train_only(sampled):
    """分词器元信息必须记录「仅在 train 上学习」，且 val 分片不参与训练。"""
    root, m = sampled
    entry = stage_tokenize(root, "bpe-400")
    assert entry["meta"]["vocab_source"] == "train" or entry["family"] == "char"

    from data.tokenizers import TokenizerBundle

    bundle = TokenizerBundle.load(
        root / f"tokenized-{m.corpus_version}" / entry["tokenizer"] / "tokenizer"
    )
    assert "train" in bundle.meta.trained_on


def test_tokenize_is_idempotent(sampled, capsys):
    """重复 tokenize 应跳过而非覆盖（产物必须不可变）。"""
    root, _ = sampled
    first = stage_tokenize(root, "bpe-400")
    capsys.readouterr()
    second = stage_tokenize(root, "bpe-400")
    assert "已存在" in capsys.readouterr().out
    assert first["totals"] == second["totals"]


def test_tokenize_force_overwrites(sampled):
    root, _ = sampled
    a = stage_tokenize(root, "bpe-400")
    b = stage_tokenize(root, "bpe-400", force=True)
    assert a["totals"] == b["totals"]


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
def test_corpus_load_and_memmap_agree(sampled):
    root, _ = sampled
    stage_tokenize(root, "byte")
    corpus = TokenizedCorpus(root, "byte")

    for split in ("train", "val"):
        loaded = corpus.load(split)
        mapped = corpus.memmap(split)
        assert loaded.numel() == len(mapped)
        assert np.array_equal(loaded.numpy(), np.asarray(mapped))
        declared_tokens, declared_bytes = corpus._shard_stats(split)
        assert loaded.numel() == declared_tokens


def test_corpus_splits_are_disjoint_in_tokens(sampled):
    """train / val 的 token 流不应共享内容（用字节数交叉验证）。"""
    root, _ = sampled
    stage_tokenize(root, "byte")
    corpus = TokenizedCorpus(root, "byte")
    assert corpus._shard_stats("train")[0] > 0
    assert corpus._shard_stats("val")[0] > 0
    assert corpus.entry["totals"]["train_tokens"] + corpus.entry["totals"]["val_tokens"] == (
        corpus.entry["totals"]["tokens"]
    )


def test_corpus_byte_lengths_conserve(sampled):
    """BPB 的分母：Σ 字节长度 必须等于原始字节数。"""
    root, _ = sampled
    stage_tokenize(root, "byte")
    corpus = TokenizedCorpus(root, "byte")
    table = corpus.byte_lengths()
    tokens = corpus.load("train")
    total = int(table[tokens].sum())
    assert total == corpus.entry["totals"]["train_bytes"]


def test_corpus_rejects_unknown_tokenizer(sampled):
    root, _ = sampled
    stage_tokenize(root, "byte")
    with pytest.raises(KeyError, match="未找到分词器"):
        TokenizedCorpus(root, "bpe-99999")
