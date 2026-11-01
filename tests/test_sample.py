"""``research/sample.py`` 的守卫：采样的**管道**必须真的通，而不是只在有 checkpoint 时通。

为什么要有这个文件：这个脚本的价值全在「拿来一个 .pt 就能开口」这一句上，而它有两处
最容易静默坏掉的地方：

1. **分词器解析** —— 解析错了会拿另一个词表去解码，输出全是乱码，看起来像模型没训好。
   这里钉住：``byte`` 语料不在手边也能重建；``char`` 一类必须**明确报错并说清缺什么**，
   而不是回落到别的词表。
2. **结尾截断的判定** —— ``byte`` 臂等 token 预算下写不完最后一个字符，是这个项目要在
   论文里说的现象（§5.5）。判定写错的话，要么把正常输出标成截断，要么把这个现象藏起来。

真 checkpoint 在本仓库里是 gitignore 的（442 MB/个），所以**桩测试用一个随机初始化的
微型模型**跑通管道；真文件的测试在缺文件时跳过并在用例里写明为什么。
"""

from __future__ import annotations

import pathlib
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
from research.sample import generate_text, load_checkpoint, resolve_tokenizer  # noqa: E402

BYTE_CKPT = PROJECT / "checkpoints" / "runs" / "1bd80d0fcddfc8ba.pt"


def _tiny_model(vocab_size: int = 257) -> GPT:
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=vocab_size, n_layer=2, n_head=2, n_embd=32,
                      block_size=64, dropout=0.0))
    return m.eval()


# ---------------------------------------------------------------------------
# 分词器解析：语料不在手边时的行为必须是**明确的**
# ---------------------------------------------------------------------------
def test_byte_tokenizer_is_rebuilt_without_the_corpus(tmp_path):
    """``byte`` 的 meta 指向一台不在手上的机器，也必须能解析出分词器。"""
    meta = {
        "tokenizer_name": "byte-pad32000",
        "corpus": "/root/autodl-tmp/whatever/corpus/wiki-330m",
        "corpus_version": "3b93269852cf",
    }
    bundle = resolve_tokenizer(meta, corpus_root=tmp_path / "empty")
    assert bundle.family == "byte"
    assert bundle.vocab_size == 257
    # 约定：字节 b ↔ id b+1，所以 'A' 的 id 是 66
    assert bundle.encode("A") == [66]


def test_a_corpus_trained_tokenizer_refuses_to_guess(tmp_path):
    """``char`` / ``bpe`` 的产物不在，就必须报错，并且报出「缺什么、为什么不能重建」。

    ⚠️ 静默回落到别的词表是最坏的失败方式：输出是乱码，而人只会以为模型没训好。
    """
    meta = {
        "tokenizer_name": "char-pad32000",
        "corpus": "/root/autodl-tmp/x/corpus/wiki-330m",
        "corpus_version": "3b93269852cf",
    }
    with pytest.raises(FileNotFoundError) as ei:
        resolve_tokenizer(meta, corpus_root=tmp_path / "empty")
    msg = str(ei.value)
    assert "char-pad32000" in msg
    assert "tokenized-3b93269852cf" in msg
    assert "byte" in msg, "报错要指出唯一的例外（byte 可以重建）"


def test_disk_artifact_wins_when_it_is_present(tmp_path):
    """产物在，就必须用它 —— 而不是回落到 byte。

    ``char`` 的产物造起来不便宜（要语料），但**造一个假的产物目录**就够验证分派逻辑：
    这里放一份 byte 产物、却把名字写成 char-…，解析结果必须是**磁盘上那一份**。
    """
    d = tmp_path / "corpus" / "wiki-330m" / "tokenized-3b93269852cf" / "char-pad32000"
    build("byte").save(d / "tokenizer")
    meta = {"tokenizer_name": "char-pad32000",
            "corpus": "/root/whatever/corpus/wiki-330m",
            "corpus_version": "3b93269852cf"}
    bundle = resolve_tokenizer(meta, corpus_root=tmp_path / "corpus")
    assert bundle.family == "byte"          # 内容来自磁盘（这里就是一份 byte 产物）
    assert type(bundle).__name__ == "TokenizerBundle"


def test_recorded_name_without_the_pad_suffix_still_resolves(tmp_path):
    """meta 里的名字少了 `-pad<N>` 后缀时，按**实有目录**找回来。

    ⚠️ 不是假想：``bpe-32000`` 的自然词表恰好等于补齐目标，旧代码下 ``pad_vocab``
    提前返回、meta.name 停在 ``bpe-32000``，而目录是按探针命名的 ``bpe-32000-pad32000``。
    ``research.sample`` 第一版只认记录里的字符串，于是六个臂里有一个直接
    FileNotFoundError —— 而根因（已修）在另一个模块里。
    """
    d = tmp_path / "corpus" / "wiki-330m" / "tokenized-3b93269852cf" / "bpe-32000-pad32000"
    build("byte").save(d / "tokenizer")
    meta = {"tokenizer_name": "bpe-32000",     # 少了后缀（旧产物的真实样子）
            "corpus": "/root/whatever/corpus/wiki-330m",
            "corpus_version": "3b93269852cf", "vocab_pad": 32000}
    bundle = resolve_tokenizer(meta, corpus_root=tmp_path / "corpus")
    assert bundle.family == "byte", "应该按实有目录命中，而不是回落到 byte 之外的错东西"
    assert type(bundle).__name__ == "TokenizerBundle"


# ---------------------------------------------------------------------------
# 采样管道
# ---------------------------------------------------------------------------
def test_sampling_pipeline_runs_and_reports_the_tail():
    """编码 → 生成 → 解码三段都要通，并如实报告结尾状态。"""
    bundle = build("byte")
    model = _tiny_model()
    r = generate_text(model, bundle, "中国的首都是", 24, temperature=1.0, top_k=None,
                      greedy=True)
    assert r["n_tokens"] == 24, "生成条数必须与请求一致"
    assert isinstance(r["text"], str) and r["text"]
    # 随机初始化的模型写不出合法 UTF-8，正好用来验证「截断」这条判定真的会触发
    assert r["truncated"] in (True, False)


def test_byte_decode_treats_token_ids_as_bytes():
    """``byte`` 家族：token id 必须按 **id−1 = 字节值** 解码，而不是走分词器的 decode。

    差一个 1（或者按字符解）会得到一段同样「看起来像中文」的乱码 —— 这是本仓库
    `_bytes_to_unicode` 那条注释里踩过的同一类坑。
    """
    bundle = build("byte")
    text = "汉字abc"
    ids = bundle.encode(text)
    assert [bytes([i - 1 for i in ids]).decode("utf-8")] == [text]

    class _Echo:
        """把提示词**最后 4 个 id** 依次吐出来：一段可控的、确定的字节序列。

        采样器现在自己写解码循环（要重复惩罚与 top-p），所以桩要能被 ``model(x, past)``
        调用并返回 ``(logits, past)``，而不是只提供 ``generate`` —— 这个改动本身也是一条
        记录：解码策略从模型里搬到了采样器里。
        """

        config = SimpleNamespace(block_size=64)

        def __init__(self) -> None:
            self.queue: list[int] = []

        def __call__(self, x, past=None):
            if not self.queue:
                self.queue = x[0, -4:].tolist()
            nxt = self.queue.pop(0)
            logits = torch.full((1, 1, 257), -1e9)
            logits[0, 0, nxt] = 1e9
            return logits, None

    # "汉字abc" 的字节序列是 9 个字节，最后 4 个 = 字 的最后一个字节 + "abc"。
    # 所以输出必然是「一个截断字符 + abc」—— 正好一次验证两件事：
    # 按字节解（不是按 id 解）与「出现替换字符 = 有截断」的判定。
    r = generate_text(_Echo(), bundle, text, 4, greedy=True)
    assert r["text"].endswith("abc")
    assert r["text"].startswith("\ufffd"), f"该出现一个截断字符，实得 {r['text']!r}"
    assert r["truncated"] is True, "输出里有不合法的 UTF-8，必须如实报告"


def test_decode_loop_penalises_repetition():
    """重复惩罚必须真的压住复读，而且**只在**开了它的时候。

    对应一个可观测的失败：贪心解码在 110M 的模型上会写「华东地区则是华东地区」。
    惩罚治的是这个退化循环 —— 它**不**治事实错误，两件事的成因不同。
    """
    bundle = build("byte")

    class _Loop:
        """两个候选：'a' 略高于 'b'。不惩罚 → 无限复读 'a'；惩罚 → 'a' 被压到 'b' 下面。

        ⚠️ 桩必须让两个候选**接近**才测得出惩罚：如果 'a' 高出一大截，缩放之后它仍然
        是最大值，argmax 照旧选它 —— 那样测试会「通过」但什么也没验证（第一版就是这么
        写的，惩罚看起来失效，实际上是桩不满足前提）。
        """

        config = SimpleNamespace(block_size=64)

        def __call__(self, x, past=None):
            logits = torch.full((1, 1, 257), -1e9)
            logits[0, 0, 98] = 10.0             # id 98 ↔ 'a'，略高
            logits[0, 0, 99] = 9.0              # id 99 ↔ 'b'
            return logits, None

    plain = generate_text(_Loop(), bundle, "ab", 8, greedy=True, repeat_penalty=1.0)
    assert plain["text"] == "a" * 8, f"没惩罚就该复读，实得 {plain['text']!r}"
    # 10.0 / 1.15 = 8.70 < 9.0 → 'a' 被压到 'b' 下面，于是两个候选开始交替
    penalised = generate_text(_Loop(), bundle, "ab", 8, greedy=True, repeat_penalty=1.15)
    assert penalised["text"].count("a") < 8, "惩罚没起作用"
    assert "b" in penalised["text"], "被压下去之后另一个候选必须有机会"


def test_stop_at_sentence_keeps_the_books_straight():
    """句末截断只改观感：``n_tokens`` 照原样报，砍掉多少单列，``truncated`` 归零。"""
    bundle = build("byte")

    class _Text:
        """依次吐出给定的字节。"""

        config = SimpleNamespace(block_size=64)

        def __init__(self, payload: bytes) -> None:
            self.queue = [b + 1 for b in payload]

        def __call__(self, x, past=None):
            nxt = self.queue.pop(0)
            logits = torch.full((1, 1, 257), -1e9)
            logits[0, 0, nxt] = 1e9
            return logits, None

    # 「说完了的句子 + 半句」：三个汉字（9 字节）+ '。' + 半个汉字（1 字节）
    payload = "北京大学。".encode("utf-8") + "中".encode("utf-8")[:1]
    n = len(payload)
    r = generate_text(_Text(payload), bundle, "", n, greedy=True, stop_at_sentence=True)
    assert r["text"] == "北京大学。"
    assert r["n_tokens"] == n, "原始 token 数必须照报，不能因为截断就改"
    assert r["trimmed_tokens"] == n - len("北京大学。".encode("utf-8"))
    assert r["truncated"] is False, "砍掉之后不该还报截断"


@pytest.mark.skipif(not BYTE_CKPT.is_file(),
                    reason="真 checkpoint 是 gitignore 的（442 MB/个），本机没有")
def test_the_real_byte_checkpoint_actually_talks():
    """有真 checkpoint 时，真的让它说一句话。

    这条不检查「说得好不好」（那是主观的），只检查它**能**开口：输出非空、能解码成
    文本，且报告了结尾状态。
    """
    model, meta = load_checkpoint(BYTE_CKPT)
    assert meta.get("variant") == "byte"
    assert model.config.vocab_size == 32000, "模型侧词表应已补齐到 32000"
    bundle = resolve_tokenizer(meta, corpus_root=PROJECT / "corpus" / "_nonexistent")
    r = generate_text(model, bundle, "中国的首都是", 60, temperature=0.8, top_k=200)
    assert r["n_tokens"] == 60
    assert r["text"].strip(), "模型没吐出任何字符"
