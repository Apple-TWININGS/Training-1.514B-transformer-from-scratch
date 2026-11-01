"""子字符臂的**管线级**测试：目录语料 → 分词产物 → 加载 → 字节守恒。

为什么单独一个文件：`tests/test_subchar.py` 验的是编码本身（纯函数），
而这里验的是**整条链路上最容易走错的那几处**，它们都在「加载产物」这一步炸，
且症状都像是分词逻辑坏了：

  * `stage_tokenize` 读 `bundle.family` 决定分支；
  * 产物里要写 `meta.json`（下游直接读它）；
  * 加载必须走 `load_bundle` 分派 —— 基类 `TokenizerBundle.load` 会先缺 meta.json，
    再用**基类的**字节守恒自检（按 token 字符串算字节），而我们的部件是私有区编码的
    0 字节 token，基类必然判「不守恒」。

这三条任意一条缺失，表现都是「产物被判为不完整 → 反复重建」，而不是一个明确的错。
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

TRAIN = "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。\n\n汉字的组合性很强。" * 30
VAL = "北京是中国的首都。\n\n上海在长江入海口。" * 10

#: **只在 val 里出现**的字。封闭词表（char / subchar）若只从 train 取字符集合，
#: 编码到这一片就抛 KeyError —— 这不是假想的：本测试正是由 wiki-330m 上的真实
#: 崩溃反推出来的（崩在 `奲` 这个字上），而当时的用例里 val 的字恰好都在 train 里，
#: 所以测试全绿。真实语料一跑就炸。
VAL_ONLY = "奲"


def _mini_corpus(root: pathlib.Path) -> pathlib.Path:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    infos = []
    for name, split, text in (("train-00000.txt", "train", TRAIN),
                              ("val-00000.txt", "val", VAL + VAL_ONLY)):
        (raw / name).write_text(text, encoding="utf-8")
        infos.append({"name": name, "split": split, "docs": text.count("\n\n") + 1,
                      "chars": len(text), "bytes": len(text.encode("utf-8"))})
    (root / MANIFEST_NAME).write_text(json.dumps(
        {"corpus_version": "subcharsmoke", "spec": {"source": "test"},
         "raw_shards": infos, "tokenized": {}, "stats": {}}, ensure_ascii=False),
        encoding="utf-8")
    return root


def test_subchar_survives_the_whole_staging_path(tmp_path):
    """分词 → 落盘 → 加载 → 字节守恒。BPB 的分母就建立在这条链路上。"""
    root = _mini_corpus(tmp_path / "mini")
    entry = stage_tokenize(root, "subchar")

    tc = TokenizedCorpus(root, entry["tokenizer"])
    bundle = load_bundle(tc.dir / "tokenizer")
    assert type(bundle).__name__ == "SubCharBundle", (
        f"加载走错了类：{type(bundle).__name__} —— 部件会被当成正文"
    )
    assert bundle.family == "subchar"

    for split, src in (("train", TRAIN), ("val", VAL + VAL_ONLY)):
        ids = tc.load_dtype(split)
        got = int(bundle.byte_lengths()[ids.long()].sum())
        want = len(src.encode("utf-8"))
        assert got == want, f"{split} 字节不守恒：{got:,} ≠ {want:,}"


def test_staged_artifact_carries_the_files_downstream_reads(tmp_path):
    """产物里必须有 meta.json / tokenizer.json / subchar.json 三件套。"""
    root = _mini_corpus(tmp_path / "mini")
    entry = stage_tokenize(root, "subchar")
    tc = TokenizedCorpus(root, entry["tokenizer"])
    d = tc.dir / "tokenizer"
    for name in ("meta.json", "tokenizer.json", "subchar.json"):
        assert (d / name).is_file(), f"产物缺 {name} —— 下游会判它不完整并反复重建"
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["family"] == "subchar" and meta["vocab_size"] > 0


def test_val_only_characters_do_not_break_the_closed_vocabulary(tmp_path):
    """val 独有的字不能让封闭词表的分词器崩掉（真实语料上一跑就炸的那条）。

    ``stage_tokenize`` 里 char / subchar 必须取**全部 shard** 的字符集合。
    只取 train 时，val 里独有的字会让 ``encode`` 抛 KeyError：
    整条 tokenize 崩在最后一片上，而前面几片已经写完了 —— 症状看起来像磁盘坏了。
    """
    root = _mini_corpus(tmp_path / "mini")
    for spec in ("subchar", "char"):
        entry = stage_tokenize(root, spec, force=True)
        tc = TokenizedCorpus(root, entry["tokenizer"])
        bundle = load_bundle(tc.dir / "tokenizer")
        ids = tc.load_dtype("val")
        assert int(ids.numel()) > 0
        # 那个字必须真的进了词表，并且能被编码
        assert bundle.encode(VAL_ONLY), f"{spec} 编码不了 val 独有的字 {VAL_ONLY}"
        assert bundle.total_bytes(bundle.encode(VAL_ONLY)) == len(VAL_ONLY.encode("utf-8"))


def test_subchar_arm_actually_trains(tmp_path, monkeypatch):
    """子字符臂必须真的能训起来（不是只能编码）。

    走 `research.runner.run_one` 的真实路径，4 步、CPU、探针关掉：
    这样能暴露「模型词表与分词器词表对不上」「token id 超界」「评测时 byte 表
    形状不对」这类问题 —— 它们在真规模（S/L 档）上会在烧掉卡时之后才出现。
    """
    from research import runner as R
    from research.runner import DEFAULTS, deep_merge

    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    cfg = deep_merge(deep_merge(DEFAULTS, {
        "model": {"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 128},
        "train": {"steps": 4, "batch": 2, "warmup_steps": 2, "eval_every": 4},
        "data": {"corpus": "docs/reports/training_data.txt", "tokenizer": "subchar",
                 "seq_len": 64, "eval_windows": 2, "probes": False},
    }), {})
    cfg["variant"] = "subchar"      # sweep 层会注入它；直接调 run_one 时要自己给
    res = R.run_one(cfg, 0)

    assert res["val_bpb"] == res["val_bpb"] and res["val_bpb"] > 0, res.get("val_bpb")
    assert res["vocab_size"] > 32000 or res["vocab_size"] > 1000, res["vocab_size"]
    assert res["tokens_seen"] == 4 * 2 * 64, res["tokens_seen"]
    # 不断言 res["variant"]：它由 sweep 层（expand）注入，而这里是直接调 run_one，
    # 拿到的是 "unnamed" —— 那是**职责不同**，不是缺陷（第一版断言错了目标）。
    # 结果行里的 tokenizer 是一个 dict（name/family/vocab_size/model_vocab_size…），
    # 不是字符串 —— 断言字符串会永远失败，而报错里其实已经把正确的结构打出来了。
    info = res["tokenizer"]
    assert isinstance(info, dict) and info["name"] == "subchar", info
    assert info["model_vocab_size"] == info["vocab_size"] == res["vocab_size"]
