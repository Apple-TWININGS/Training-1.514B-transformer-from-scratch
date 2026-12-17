"""`char` 家族的 fertility **恒等式**：一个字一个 token ⇒ ``chars_per_token == 1.0``。

⚠️ 为什么这条值得单独一个文件：**它是全库唯一一条「不需要参照物就能判对错」的
fertility 断言。** 别的数（B/token、名次、各粒度的覆盖倍数）都要两份产物互相比才知道
谁错；这一条只看一个数，所以它能当场指出错的那一份。

它确实抓到过：`fertility-k12.json` 的 wiki 列给 **1.0325**，而
`fertility-crossdomain.json` 给 **1.0000**。恒等式直接判定前者错 —— 根因是
`measure_fertility.py` 拿**磁盘字节**（Windows 上被 CRLF 抬高过 10,730,158 B）
当成了文档间的分隔符字符数，加到 `chars` 上。

⚠️ 而这条守卫**住在仓库外等于没有**：一条只在人手动跑时才生效的自检，CI 看不见。
所以判据搬进 `research/fertility_guard.py`，**仓库外的 `measure_fertility.py` 改为调用它** ——
两边只有一份逻辑；这个文件测的就是那个函数。

⚠️ 本节末条是**元测试**：它证明测试**因为判据而红**，不是因为 `assert` 会抛而红。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.tokenizers import build  # noqa: E402
from research.fertility_guard import CHAR_IDENTITY_TOL, check_char_identity  # noqa: E402

MIXED = "清华大学计算机系。\n\nThe quick brown fox 跳过了 3 只懒狗。\n汉字ABC123，。！\n"


def chars_per_token(bundle, text: str) -> float:
    """这一条就是那个「只看一个数」的判据。"""
    return len(text) / max(len(bundle.encode(text)), 1)


def test_char_tokenizer_is_one_token_per_character():
    """`char` 词表是一个字一个 token —— 与语料无关、与语言无关，是**定义使然**。"""
    b = build("char", train_text=MIXED * 3)
    assert len(b.encode(MIXED)) == len(MIXED), "char 分词器给出的 token 数 ≠ 字符数"
    assert chars_per_token(b, MIXED) == pytest.approx(1.0, rel=CHAR_IDENTITY_TOL)


def test_identity_holds_for_text_the_vocab_never_saw():
    """⚠️ 词表外字符退化成一个 ``<unk>``，**仍然是 1 个 token** —— 所以恒等式照样成立。

    这条把「恒等式不是因为词汇表恰好覆盖了这段文本」排除掉。
    """
    b = build("char", train_text="只有这几个字。")
    unseen = "𠀀𠀁𝕏🌈汉字与符号，。！\n"
    assert chars_per_token(b, unseen) == pytest.approx(1.0, rel=CHAR_IDENTITY_TOL)


def test_identity_holds_on_a_real_corpus_shard(tmp_path):
    """在真实语料分片上也算一遍 —— 构造字符串过、真实分片不过，说明别处有问题。"""
    from data.pipeline import MANIFEST_NAME, CorpusSpec, stage_sample

    body = ("本院认为，被告人以非法占有为目的，秘密窃取他人财物，其行为已构成盗窃罪。\n"
            "The invention discloses a compiling method, a device and a storage medium.\n") * 40
    docs = [body + f"\n第 {i} 段。" for i in range(30)]
    spec = CorpusSpec(source="t", target_tokens=10**9, min_chars=1, shard_chars=10**7,
                      val_frac=0.2)
    stage_sample(iter(docs), tmp_path, spec)
    shard = tmp_path / "raw" / "train-00000.txt"
    text = shard.read_text(encoding="utf-8")
    b = build("char", train_text=text)
    assert chars_per_token(b, text) == pytest.approx(1.0, rel=CHAR_IDENTITY_TOL)
    assert (tmp_path / MANIFEST_NAME).is_file()


def test_disk_bytes_are_not_char_counts(tmp_path):
    """**根因守卫**：磁盘字节数不是字符数，把差额当成字符会按「行数」抬高读数。

    这正是 `fertility-k12.json` 那个 1.0325 的形状：`Path.write_text` 在 Windows 上把
    ``\\n`` 写成 ``\\r\\n``，于是 ``st_size − len(text.encode()) == 文本里的换行个数``。
    """
    text = ("甲乙丙丁\n" * 5) + "戊己庚辛"
    p = tmp_path / "shard.txt"
    p.write_text(text, encoding="utf-8", newline="\r\n")
    lf_bytes = len(text.encode("utf-8"))
    n_newlines = text.count("\n")
    assert p.stat().st_size - lf_bytes == n_newlines, "磁盘字节与文本字节的差额应等于换行数"

    # 用磁盘字节当字符数，会恰好把 chars_per_token 抬高成下面这个值
    b = build("char", train_text=text)
    tokens = len(b.encode(text))
    inflated = (len(text) + (p.stat().st_size - lf_bytes)) / tokens
    assert inflated > 1.0 + CHAR_IDENTITY_TOL, "构造的污染没有把比率顶出容差，测不到东西"


def test_the_guard_can_go_red():
    """⚠️ **「跑过了」≠「接上了」**：守卫必须被证明**会红**，而且红的原因是判据，不是断言。

    喂一个照真实事故量级造出来的污染值（CRLF 把 ``chars`` 抬高 3.25% ⇒ 1.0325），
    断言 `check_char_identity` **返回非空**且描述里含那个比值。
    """
    polluted = {"char-pad32000": {"family": "char",
                                 "wiki": {"chars_per_token": 1.032482}}}
    bad = check_char_identity(polluted)
    assert bad, "被 CRLF 污染的 chars 没被守卫拒绝"
    assert "1.032482" in bad[0], f"违规描述里没带比值，读的人无从判断：{bad[0]}"


def test_the_guard_is_not_vacuous_tolerance_meta_check():
    """⚠️ **元测试**：把容差放到 1e6，同一个污染值**必须不再报违规**。

    这条证明上面那条测试**确实依赖那条判据**（`abs(cpt − 1) > tol`），
    而不是「恒真」—— 若有人把判据改成「什么都接受」，这条会红。
    """
    polluted = {"char-pad32000": {"family": "char", "wiki": {"chars_per_token": 1.032482}}}
    assert check_char_identity(polluted), "默认容差下应报违规"
    assert check_char_identity(polluted, tol=1e6) == [], "容差放到 1e6 后不该再报违规"
    assert check_char_identity(polluted, tol=1e-9), "容差收紧后仍应报违规"


def test_the_guard_only_applies_to_the_char_family():
    """⚠️ 非 `char` 家族一律跳过 —— 这条恒等式只对「一字符一 token」的词表成立。

    把 BPE 的 3.9934 也算成违规，守卫就成了噪声，而噪声会被无视。
    """
    mixed = {"bpe-32000-pad32000": {"family": "bpe", "wiki": {"chars_per_token": 3.9934}},
             "char-pad32000": {"family": "char", "wiki": {"chars_per_token": 1.0}}}
    assert check_char_identity(mixed) == []


def test_the_guard_ignores_rows_without_the_metric():
    """缺字段（或整列不存在）不该报违规 —— 缺数据不是违规，另有人管。"""
    assert check_char_identity({}) == []
    assert check_char_identity({"c": {"family": "char"}}) == []
    assert check_char_identity({"c": {"family": "char", "wiki": {"tokens": 5}}}) == []


def test_guard_cli_exits_nonzero_on_violation(tmp_path):
    """`exit 2` 那条要有测试：违规时**主流程退出码非零**，好让调用方拦得住。

    用 subprocess 跑最小复现 —— 测的是真实的进程退出码，不是「函数返回值像那么回事」。
    """
    import json
    import subprocess

    good = {"tokenizers": {"char-pad32000": {"family": "char",
                                             "wiki": {"chars_per_token": 1.0}}}}
    bad = {"tokenizers": {"char-pad32000": {"family": "char",
                                            "wiki": {"chars_per_token": 1.032482}}}}
    gp, bp = tmp_path / "good.json", tmp_path / "bad.json"
    gp.write_text(json.dumps(good), encoding="utf-8")
    bp.write_text(json.dumps(bad), encoding="utf-8")

    def run(p: pathlib.Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "research.fertility_guard", str(p)],
                              cwd=str(PROJECT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    r_ok, r_bad = run(gp), run(bp)
    assert r_ok.returncode == 0, f"合规输入竟然非零退出：{r_ok.stdout}{r_ok.stderr}"
    assert r_bad.returncode == 2, f"违规输入的退出码应为 2，实际 {r_bad.returncode}"
    assert "1.032482" in (r_bad.stdout + r_bad.stderr), "违规输出里没带那个比值"
