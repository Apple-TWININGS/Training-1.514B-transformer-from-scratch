"""定性生成：**空输出必须是错误，不能是结果**。

这个模块出过两个 bug，两个都不报错、只是安静地产出空东西 —— 而报告里
每一行都写着「生成 0 字」，看起来像**模型不会写字**，不像代码写错了：

1. ``gen_ids = out[0].tolist()[len(ids):]``
   ``model.generate`` 返回的**只有新生成的 token**，于是从一段 64 token 的
   输出上切掉 96 个 prompt token —— 永远是空的。
2. 分词器是**重建**出来的::

       build_from_spec(spec, train_text="占位", vocab_pad=pad)

   ``char`` 的词表就是文本的字符集，所以用两个字建出来的词表只有 3 个
   token。它 encode 得动任何输入（全落到 ``<unk>``=0）、不抛任何异常，
   而 ``decode`` 对任何真实 id 都返回空串。

第 2 个之所以能活一整夜，是因为 ``tests/test_checkpoint.py`` 里的那条测试
**用的是同一段占位重建**，而它的断言是 ``isinstance(text, str)`` —— 空串
永远是 str。测量和断言同时错在同一个方向上，就没有任何东西会报警。

所以这里钉住的是**语义**，不是「有没有抛异常」：
分词器必须与训练时同源（用**往返**来证），空生成必须抛错。
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402

from data.pipeline import MANIFEST_NAME, stage_tokenize  # noqa: E402
from research import runner as R  # noqa: E402
from research.qualitative import load_tokenizer  # noqa: E402
from research.runner import DEFAULTS, deep_merge  # noqa: E402

TRAIN_A = "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。"
TRAIN_B = "长江是中国最长的河流。\n\n汉字有几万个，常用的只有几千个。"
VAL = "北京是中国的首都。\n\n上海在长江入海口。"


def _tiny_corpus(root: pathlib.Path, chars: int = 0) -> pathlib.Path:
    """最小目录语料（与 tests/test_token_cache.py 同一套做法）。

    ``chars > 0`` 时把 train 分片堆到指定长度 —— 探针构造要求至少
    ``4 × n_per_group`` 个合格窗口（默认 128 个 × 512 字 ≈ 65k 字），
    几百字的语料会在 ``collect`` 那一步直接抛「合格窗口不足」。
    """
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    train_a, val_a = TRAIN_A, VAL
    if chars:
        # ⚠️ 两件事都必须做，缺一个都报「合格窗口不足」：
        #    1. **val 分片也要够长** —— 候选窗口取自 val（`build_probe_sets`
        #       的第一个参数），只有 train 长是没用的；
        #    2. 文本要**逐窗口不同** —— `collect` 会按内容去重，重复段只剩 1 个候选。
        #       做法：同一段按不同相位轮转。别插数字做区分（数字占比判据 ≤5%）。
        pool = TRAIN_A + TRAIN_B + "北京是中国的首都，上海在长江入海口，汉字有几万个。"
        train_a = "".join(
            pool[i % len(pool):] + pool[:i % len(pool)]
            for i in range(chars // len(pool) + 1)
        )[:chars]
        val_a = "".join(
            pool[(i + 7) % len(pool):] + pool[:(i + 7) % len(pool)]
            for i in range(chars // len(pool) + 1)
        )[:chars]
    infos = []
    for name, split, text in (("train-00000.txt", "train", train_a),
                              ("train-00001.txt", "train", TRAIN_B),
                              ("val-00000.txt", "val", val_a)):
        (raw / name).write_text(text, encoding="utf-8")
        infos.append({"name": name, "split": split, "docs": text.count("\n\n") + 1,
                      "chars": len(text), "bytes": len(text.encode("utf-8"))})
    (root / MANIFEST_NAME).write_text(
        json.dumps({"corpus_version": "testqual", "spec": {"source": "test"},
                    "raw_shards": infos, "tokenized": {}, "stats": {}},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return root


def test_load_tokenizer_reads_the_staged_artifact(tmp_path):
    """目录语料 → 必须读 ``stage_tokenize`` 落盘的那一份。

    判据是**往返**：``decode(encode(x)) == x``。占位重建的分词器在
    ``encode`` 上会「成功」（全部变 ``<unk>``），只有往返能戳穿它。
    """
    corpus = _tiny_corpus(tmp_path / "mini")
    stage_tokenize(corpus, "char")

    bundle, src = load_tokenizer(corpus, {"tokenizer_spec": "char",
                                         "tokenizer_name": "char"})
    assert "落盘产物" in src, f"没有走落盘产物这条路：{src}"
    text = TRAIN_A + TRAIN_B
    assert bundle.decode(bundle.encode(text)) == text, "往返不一致"
    assert bundle.vocab_size >= 20, (
        f"词表只有 {bundle.vocab_size} —— 这是占位重建的指纹（'占位' 的字符集 + unk）"
    )


def test_load_tokenizer_round_trips_on_a_file_corpus():
    """单文件语料 → 用**文件本身的文本**重建，与 runner 的做法一致。

    ⚠️ 往返用的样本必须**取自该文件本身**。``char`` 的词表就是文件的字符集，
    随手写一句含文件里没有的字的话（例如 docs/reports/training_data.txt 里没有「京」「江」），
    那些字会编码成 ``<unk>``，解码回来**直接消失**：不是报错，是静默丢字。
    这也是一条值得记住的性质 —— 定性的「生成 0 字」和它是同一类故障。
    """
    corpus = PROJECT / "docs/reports/training_data.txt"
    bundle, src = load_tokenizer(corpus, {"tokenizer_spec": "char"})
    assert "文本重建" in src
    probe = corpus.read_text(encoding="utf-8")[1000:1400]
    assert probe.strip(), "取样位置超出了文件长度"
    assert bundle.decode(bundle.encode(probe)) == probe, "往返不一致"


def test_load_tokenizer_refuses_a_placeholder_rebuild(tmp_path):
    """没有 manifest 的目录语料必须**报错**，不许退回占位重建。

    这是那个 bug 的直接防线：占位重建不会抛任何异常，只会让后面每一行
    都变成「生成 0 字」。宁可在这里明确失败。
    """
    corpus = tmp_path / "bare"
    (corpus / "raw").mkdir(parents=True)
    (corpus / "raw" / "train-00000.txt").write_text(TRAIN_A, encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="占位"):
        load_tokenizer(corpus, {"tokenizer_spec": "char", "tokenizer_name": "char"})


def test_prompt_cache_is_actually_wired_up(tmp_path, monkeypatch):
    """提示词缓存必须**真的启用**，不能只是写在 docstring 里。

    实测踩过：`_prompts_from_probe_suite` 有 `cache_dir` 参数，而生产调用点
    `generate_table` 不带参数调它 —— 参数默认 None，于是「结果落盘缓存」
    这句话是假的，每跑一次都重付一次 6 分钟的 bigram PMI（那一夜连烧四轮）。
    而且那行缓存代码里还写着 ``Path(...)``（模块只 import 了 ``pathlib``）：
    因为从没被执行过，这个会立刻 NameError 的错也一直没暴露。

    两件事都要钉：
    1. 缓存本身有效 —— 第二次调用**不问**构造过程（构造函数换成会抛异常的替身）；
    2. 生产路径**真的把缓存目录传下去了** —— 用替身断言它收到的 ``cache_dir``
       就是 ``PROMPT_CACHE_DIR``。
    """
    from research import compositional, qualitative as Q

    corpus = _tiny_corpus(tmp_path / "mini", chars=100_000)   # 必须有够多汉字
    cache = tmp_path / "cache"

    first = Q._prompts_from_probe_suite(corpus, groups=("rare_bound",), cache_dir=cache)
    assert first, "第一次调用没拿到提示词"
    assert list(cache.glob("prompts-*.json")), "缓存文件没写出来"

    def _boom(*a, **k):
        raise AssertionError("缓存没生效：第二次调用又去构造探针了")

    monkeypatch.setattr(compositional, "build_probe_sets", _boom)
    assert Q._prompts_from_probe_suite(corpus, groups=("rare_bound",),
                                       cache_dir=cache) == first

    # 生产调用点传的是不是同一个目录？
    monkeypatch.setattr(Q, "PROMPT_CACHE_DIR", cache)
    seen = {}

    def _capture(corpus, **kw):
        seen.update(kw)
        return {"rare_bound": ["测试"]}

    monkeypatch.setattr(Q, "_prompts_from_probe_suite", _capture)
    # 模型替身：只需要 config.block_size 与 generate()（返回「新 token」）
    fake_model = type("M", (), {
        "config": type("C", (), {"block_size": 64})(),
        "generate": lambda self, x, **kw: __import__("torch").tensor([[1, 2]]),
    })()
    monkeypatch.setattr(Q, "_load_model", lambda *a, **k: (
        fake_model, {"tokenizer_spec": "char", "tokenizer_name": "char"},
    ))
    monkeypatch.setattr(Q, "load_tokenizer", lambda *a, **k: (
        type("B", (), {"encode": lambda self, s: [1, 2],
                       "decode": lambda self, ids: "字"})(), "替身"
    ))
    from research.jsonl import append_jsonl
    results = tmp_path / "r.jsonl"
    append_jsonl(results, {"run_id": "x", "variant": "char", "seed": 0, "val_bpb": 2.0,
                           "vocab_size": 10, "checkpoint": __file__, "probe_bpb": {}})
    Q.generate_table(results, corpus, max_new_tokens=2, device="cpu")
    assert seen.get("cache_dir") == cache, (
        f"generate_table 没有把缓存目录传下去（收到 {seen.get('cache_dir')!r}）—— "
        f"声明了缓存却没接线，每跑一次都白付一次探针构造"
    )


def test_truncated_characters_are_marked_not_emitted():
    """报告里**不许**出现裸 U+FFFD。

    两条约束在这里对撞：我们要展示一个被截断的字符（byte 分词器用完预算时
    必然出现），而仓库的编码守卫把跟踪文件里的 U+FFFD 判为「写入事故的残骸」
    —— 那条判据抓到过真实事故，不能为了一篇报告放宽。
    所以展示时换成 ``⟨U+FFFD⟩`` 标记，计数仍然按原始文本算。
    """
    from research.qualitative import _display

    assert _display("abc\ufffd") == "abc⟨U+FFFD⟩"
    assert _display("abc") == "abc"
    assert _display("") == ""


def test_generate_table_produces_non_empty_text(tmp_path, monkeypatch):
    """端到端：真的训一个 4 步的小模型，生成出来的**必须是非空文字**。

    这条测试是整件事的重点。上面三个测的是零件，而真正的故障发生在装配好的
    链路上 ——「报告里每行 0 字」正是端到端的产物。

    提示词来源被替换成固定的一段（探针构造本身由 ``test_compositional.py``
    覆盖）：这里要测的是「分词器 + 模型 + 解码」这一段，把它和探针构造解耦，
    测试才跑得动也才指得准。
    """
    from research import qualitative as Q
    from research.jsonl import append_jsonl

    monkeypatch.setattr(
        Q, "_prompts_from_probe_suite",
        lambda corpus, **kw: {"rare_bound": ["清华大学计算机系。"],
                              "rare_free": ["长江是中国最长的河流。"]},
    )
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    cfg = deep_merge(deep_merge(DEFAULTS, {
        "model": {"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 128},
        "train": {"steps": 4, "batch": 2, "warmup_steps": 2, "eval_every": 4},
        "data": {"corpus": "docs/reports/training_data.txt", "tokenizer": "char", "seq_len": 64,
                 "eval_windows": 2, "probes": False, "save_checkpoint_seeds": [0]},
    }), {})
    res = R.run_one(cfg, 0)

    results = tmp_path / "r.jsonl"
    append_jsonl(results, {
        "run_id": "x", "variant": "char", "seed": 0, "val_bpb": res["val_bpb"],
        "vocab_size": res["vocab_size"], "checkpoint": res["checkpoint"],
        "probe_bpb": {},
    })

    text = Q.generate_table(results, PROJECT / "docs/reports/training_data.txt",
                            max_new_tokens=8, top_k=0, device="cpu")
    assert "没有 checkpoint" not in text
    assert "生成 8 token" in text, f"没生成到 8 个 token：\n{text[:800]}"
    assert "生成 0 token" not in text and "**0 字**" not in text, (
        f"生成出空文本 —— 这正是那个故障：\n{text[:1200]}"
    )
    # 汇总表是论文引用「等 token ≠ 等文本」的地方，必须真的生成出来
    assert "等 token 预算下各变体写出多少字" in text
    row = next(l for l in text.splitlines() if l.startswith("| `char` |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "2", f"样本数应为 2（两组提示词）：{cells}"
    assert cells[2] == "16", f"token 总数应为 2×8：{cells}"
    assert float(cells[4]) > 0, f"字/token 不该是 0：{cells}"
    assert cells[5].endswith("/2"), f"截断计数的分母应是样本数：{cells}"
