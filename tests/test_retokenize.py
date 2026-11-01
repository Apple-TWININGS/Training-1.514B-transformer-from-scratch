"""``research/retokenize.py`` 的守卫：**id 空间必须属于同一个分词器**。

这个工具存在的唯一理由，是避免一个**不报错**的灾难：拿 A 语料训出来的分词器去切
B 语料，却顺手用了 B 自带的词表 —— 两边 id 空间不同，训练照跑、形状全对，
只是每个 token 的语义都错位了。损失停在「随机猜」附近，而人第一反应是调学习率。

所以这里钉的是两件事：
1. 切出来的 id 与「直接用那个分词器 encode」逐位一致（不是「差不多」）；
2. **换一个分词器，id 就不一样** —— 若两种词表给出相同 id，说明测试本身没测到东西。
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.pipeline import MANIFEST_NAME, TokenizedCorpus  # noqa: E402
from data.tokenizers import build, load_bundle  # noqa: E402
from research.retokenize import retokenize  # noqa: E402

TRAIN = "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。\n" * 20
VAL = "北京是中国的首都。\n\n上海在长江入海口。\n" * 5


def _corpus(root: pathlib.Path, version: str = "retok1") -> pathlib.Path:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    infos = []
    for fname, split, text in (("train-00000.txt", "train", TRAIN),
                               ("val-00000.txt", "val", VAL)):
        (raw / fname).write_text(text, encoding="utf-8")
        infos.append({"name": fname, "split": split, "chars": len(text),
                      "bytes": len(text.encode("utf-8"))})
    (root / MANIFEST_NAME).write_text(json.dumps(
        {"corpus_version": version, "spec": {}, "raw_shards": infos,
         "tokenized": {}, "stats": {}}, ensure_ascii=False), encoding="utf-8")
    return root


def test_ids_are_bit_identical_to_the_reused_tokenizer(tmp_path):
    """切出来的 token 流必须等于「读原文 → 用那个分词器 encode」。"""
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    bundle = build("char", train_text=TRAIN + VAL)      # 假装这是别处训好的分词器
    bundle.save(tokdir)

    retokenize(src, tokdir, "char-of-source")

    tc = TokenizedCorpus(src, "char-of-source")
    ids = tc.load_dtype("train").long().tolist()
    assert ids == bundle.encode(TRAIN)
    # val 分开存，别串了
    assert tc.load_dtype("val").long().tolist() == bundle.encode(VAL)


def test_a_different_tokenizer_gives_a_different_id_space(tmp_path):
    """**反向检查**：换一个分词器，id 必须不一样 —— 否则上面的测试没测到东西。

    这正是那个静默灾难的样子：如果两种词表给出相同 id，那么「用错词表」就不会有
    任何可观察的后果，工具也就没有存在的必要了。
    """
    src = _corpus(tmp_path / "target")
    a, b = tmp_path / "a", tmp_path / "b"
    build("char", train_text=TRAIN + VAL).save(a)
    # 只见过一半字符的词表 ⇒ 字符集不同 ⇒ id 映射不同
    build("char", train_text="清华大学。\n" * 10).save(b)

    retokenize(src, a, "char-of-a")
    retokenize(src, b, "char-of-b", force=True)
    tc = TokenizedCorpus(src, "char-of-a")
    ia = tc.load_dtype("train").long().tolist()
    ib = TokenizedCorpus(src, "char-of-b").load_dtype("train").long().tolist()
    assert ia != ib, "两个不同词表给出了相同 id —— 那说明 id 空间没有绑在分词器上"


def test_manifest_entry_records_the_source_tokenizer(tmp_path):
    """登记名要带来源，manifest 里也要留下出处 —— 否则查不出这份产物是谁切出来的。"""
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    build("char", train_text=TRAIN + VAL).save(tokdir)
    entry = retokenize(src, tokdir, "char-of-source")
    assert entry["reused_tokenizer_from"] == str(tokdir)
    assert entry["totals"]["train_tokens"] == len(build("char", train_text=TRAIN + VAL)
                                                  .encode(TRAIN))
    mf = json.loads((src / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert "char-of-source" in mf["tokenized"]


def test_refuses_to_overwrite_silently(tmp_path):
    """已有同名登记时必须报错 —— 覆盖会让两份不同 id 空间的产物悄悄换人。"""
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    build("char", train_text=TRAIN + VAL).save(tokdir)
    retokenize(src, tokdir, "dup")
    with pytest.raises(FileExistsError):
        retokenize(src, tokdir, "dup")
    retokenize(src, tokdir, "dup", force=True)      # 显式 force 才行


def test_the_tokenizer_artifact_travels_with_the_ids(tmp_path):
    """分词器产物必须**跟着 id 流一起落盘** —— 否则字节表加载不了。

    ⚠️ 实测踩过：漏拷产物时 `TokenizedCorpus.byte_lengths()`（BPB 的分母）会报
    「No such file or directory」，而报错位置在字节表，看起来像语料产物坏了。
    它同时是自证材料：这份 id 流是哪个分词器切的。
    """
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    build("char", train_text=TRAIN + VAL).save(tokdir)
    retokenize(src, tokdir, "char-of-source")

    out_tok = src / "tokenized-retok1" / "char-of-source" / "tokenizer"
    assert (out_tok / "tokenizer.json").is_file()
    assert (out_tok / "meta.json").is_file()
    reloaded = load_bundle(out_tok)
    assert reloaded.encode(TRAIN) == build("char", train_text=TRAIN + VAL).encode(TRAIN)
    # 字节表也要能算（BPB 的分母）
    tc = TokenizedCorpus(src, "char-of-source")
    assert int(tc.byte_lengths().sum()) > 0


def test_load_bundle_is_used_not_rebuilt(tmp_path):
    """复用的一定是**产物本身**（含补齐信息），不是「按 spec 重建一个」。"""
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    build("char", train_text=TRAIN + VAL, vocab_pad=32000).save(tokdir)
    entry = retokenize(src, tokdir, "char-padded")
    on_disk = load_bundle(tokdir)
    assert entry["meta"]["vocab_pad"] == on_disk.model_vocab_size == 32000
    assert np.dtype(entry["dtype"]) == np.uint16


def test_batch_chars_gives_bit_identical_ids(tmp_path):
    """加速档（``batch_chars``）必须与单次 encode **逐位相同** —— 否则它只是在更快地切错。"""
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    bundle = build("char", train_text=TRAIN + VAL)
    bundle.save(tokdir)

    retokenize(src, tokdir, "batched", batch_chars=17)      # 故意取一个不整除的值
    a = TokenizedCorpus(src, "batched").load_dtype("train").long().tolist()

    retokenize(src, tokdir, "single", force=True)
    b = TokenizedCorpus(src, "single").load_dtype("train").long().tolist()

    assert a == b == bundle.encode(TRAIN)
    mf = json.loads((src / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert mf["tokenized"]["batched"]["meta"]["encode_batch_chars"] == 17


def test_batch_chars_verification_actually_fires(tmp_path, monkeypatch):
    """反向检查：若批量路径算错，校验必须**抛错**而不是静默产物化。

    用一个故意把尾片丢掉的假 ``encode_batch`` —— 这正是「边界被切坏」的样子。
    """
    src = _corpus(tmp_path / "target")
    tokdir = tmp_path / "tok"
    bundle = build("char", train_text=TRAIN + VAL)
    bundle.save(tokdir)

    real = load_bundle(tokdir)

    class Sabotaged:
        def __getattr__(self, k):
            return getattr(real, k)

        def encode_batch(self, texts):
            return [list(real.encode(t)) for t in texts[:-1]]     # 丢掉最后一片

    monkeypatch.setattr("research.retokenize.load_bundle", lambda _d: Sabotaged())
    with pytest.raises(RuntimeError, match="不一致"):
        retokenize(src, tokdir, "sabotaged", batch_chars=17)


def test_verify_plan_always_covers_the_last_shard():
    """抽查计划**必定含最后一个分片** —— 它通常不满一个批次，是批处理最易错的地方。

    固定 seed ⇒ 结果可复现，所以「抽查了哪几个」能写进产物，而不是一句「抽查过了」。
    """
    from research.retokenize import _verify_plan

    assert _verify_plan(1, 4) == [0]
    assert _verify_plan(3, 4) == [0, 1, 2]
    for n in (167, 40, 7, 2):
        plan = _verify_plan(n, 4)
        assert plan[-1] == n - 1, f"{n} 个分片时没抽查到最后一个：{plan}"
        assert len(plan) >= min(4, n), f"{n} 个分片时抽查太少：{plan}"
    assert _verify_plan(167, 4) == _verify_plan(167, 4), "同一 seed 必须给同一计划"


def test_batch_chars_verifies_more_than_one_shard(tmp_path):
    """分片数 ≥3 时，产物里要能看到**多个**被逐位校验的分片名，而不是只有一个。"""
    root = tmp_path / "many"
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    docs = ["分片内容甲乙丙丁" * 400 for _ in range(3)]
    infos = []
    for i, t in enumerate(docs):
        name = f"train-{i:05d}.txt"
        (raw / name).write_text(t, encoding="utf-8")
        infos.append({"name": name, "split": "train", "chars": len(t),
                      "bytes": len(t.encode("utf-8"))})
    (root / MANIFEST_NAME).write_text(json.dumps(
        {"corpus_version": "many1", "spec": {}, "raw_shards": infos,
         "tokenized": {}, "stats": {}}, ensure_ascii=False), encoding="utf-8")

    tokdir = tmp_path / "tok3"
    bundle = build("char", train_text="".join(docs))
    bundle.save(tokdir)
    entry = retokenize(root, tokdir, "char-of-many", batch_chars=101)
    checked = entry["meta"]["encode_batch_verified_shards"]
    assert len(checked) == 3, f"只校验了 {checked}"
    assert checked[-1] == "train-00002.txt"
    ids = TokenizedCorpus(root, "char-of-many").load_dtype("train").long().tolist()
    assert ids == bundle.encode("".join(docs))
