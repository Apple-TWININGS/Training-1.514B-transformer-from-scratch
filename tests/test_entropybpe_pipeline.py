"""熵分块臂的**管线级**测试：目录语料 → 分词产物 → 加载 → 真的能训起来。

与 ``test_subchar_pipeline.py`` 同一套理由：纯函数级测试（``test_entropybpe.py``）
验不出「加载产物」那一步的问题，而那里坏掉的表现是「产物被判不完整 → 反复重建」，
不是一条明确的错。这条臂还多两件必须随产物走的东西：**熵表**（``entropy.npz``）
与 **θ / 切片长度**（``entropybpe.json``）—— 少任何一件，加载后的分块就与训练时
写进 ``.bin`` 的那一份不同，而训练读的正是磁盘上那一份。
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.pipeline import MANIFEST_NAME, TokenizedCorpus, stage_tokenize  # noqa: E402
from data.tokenizers import load_bundle  # noqa: E402

SPEC = {"family": "entropybpe", "vocab_size": 2000, "target_mean_bytes": 4.0}

TRAIN = (
    "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。\n\n汉字的组合性很强。"
    "\n\nThe quick brown fox jumps over the lazy dog.\n\n"
) * 30
VAL = "北京是中国的首都。\n\n上海在长江入海口。" * 10


def _mini_corpus(root: pathlib.Path) -> pathlib.Path:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    infos = []
    for name, split, text in (("train-00000.txt", "train", TRAIN),
                              ("val-00000.txt", "val", VAL)):
        (raw / name).write_text(text, encoding="utf-8")
        infos.append({"name": name, "split": split, "docs": text.count("\n\n") + 1,
                      "chars": len(text), "bytes": len(text.encode("utf-8"))})
    (root / MANIFEST_NAME).write_text(json.dumps(
        {"corpus_version": "entropybpesmoke", "spec": {"source": "test"},
         "raw_shards": infos, "tokenized": {}, "stats": {}}, ensure_ascii=False),
        encoding="utf-8")
    return root


def test_entropybpe_survives_the_whole_staging_path(tmp_path):
    """分词 → 落盘 → 加载 → 字节守恒。BPB 的分母就建立在这条链路上。"""
    root = _mini_corpus(tmp_path / "mini")
    entry = stage_tokenize(root, SPEC)

    tc = TokenizedCorpus(root, entry["tokenizer"])
    bundle = load_bundle(tc.dir / "tokenizer")
    assert type(bundle).__name__ == "EntropyBpeBundle", (
        f"加载走错了类：{type(bundle).__name__} —— 分块与熵表都不会被用上"
    )
    assert bundle.family == "entropybpe"

    for split, src in (("train", TRAIN), ("val", VAL)):
        ids = tc.load_dtype(split)
        got = int(bundle.byte_lengths()[ids.long()].sum())
        want = len(src.encode("utf-8"))
        assert got == want, f"{split} 字节不守恒：{got:,} ≠ {want:,}"


def test_staged_artifact_carries_everything_downstream_reads(tmp_path):
    """产物里四件套缺一不可：meta / tokenizer / entropy.npz / entropybpe.json。"""
    root = _mini_corpus(tmp_path / "mini")
    entry = stage_tokenize(root, SPEC)
    tc = TokenizedCorpus(root, entry["tokenizer"])
    d = tc.dir / "tokenizer"
    for name in ("meta.json", "tokenizer.json", "entropy.npz", "entropybpe.json"):
        assert (d / name).is_file(), f"产物缺 {name} —— 下游会判它不完整并反复重建"
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["family"] == "entropybpe" and meta["vocab_size"] > 256
    cfg = json.loads((d / "entropybpe.json").read_text(encoding="utf-8"))
    assert cfg["entropy_order"] == 2 and cfg["entropy_bytes"] > 0
    assert cfg["chunk_chars"] > 0


def test_entropybpe_arm_actually_trains(tmp_path, monkeypatch):
    """这条臂必须真的能训起来（不是只能编码）。

    走 ``research.runner.run_one`` 的真实路径，4 步、CPU、探针关掉：暴露
    「模型词表与分词器词表对不上」「token id 超界」「评测时 byte 表形状不对」
    这类问题 —— 它们在真规模上会在烧掉卡时之后才出现。
    """
    from research import runner as R
    from research.runner import DEFAULTS, deep_merge

    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    cfg = deep_merge(deep_merge(DEFAULTS, {
        "model": {"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 128},
        "train": {"steps": 4, "batch": 2, "warmup_steps": 2, "eval_every": 4},
        "data": {"corpus": "docs/reports/training_data.txt", "tokenizer": SPEC,
                 "seq_len": 64, "eval_windows": 2, "probes": False},
    }), {})
    cfg["variant"] = "entropybpe"
    res = R.run_one(cfg, 0)

    assert res["val_bpb"] == res["val_bpb"] and res["val_bpb"] > 0, res.get("val_bpb")
    assert res["tokens_seen"] == 4 * 2 * 64, res["tokens_seen"]
    info = res["tokenizer"]
    assert isinstance(info, dict) and info["family"] == "entropybpe", info
    assert info["model_vocab_size"] == info["vocab_size"] == res["vocab_size"]
