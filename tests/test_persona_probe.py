"""人格渗漏探针：**判据必须机械、可复现，且尺子先自检一次**。

这个模块的风险不是崩，是**安静地给出 0**：若词表扫描写错、或生成全是空串，
「渗漏率 0.00」看起来就是「没有渗漏」这个结论本身。所以这里钉住三件事：

1. 扫描规则是**最长匹配优先、不重叠** —— 朴素 ``count`` 会把「大模型」里的「模型」
   重复计一次，密度读数就变成了词表冗余度的函数；
2. 固定种子必须**每条不同**（全 0 会让 32 条样本共享同一个随机流，跑两次也不一样）；
3. 空生成必须抛错，而不是写进结果；
4. **渲染器只吃生产者真产的字段**。曾经用一手搓的 dict 喂 ``format_report``，里面塞着
   ``summarize()`` 从不产出的 ``leak_terms`` ⇒ 11 条测试全绿，而 ``main()`` 一到渲染就
   ``KeyError``，且崩点在写 ``--out`` **之前**：32 条生成全跑完，样本一个字节没落盘。
   现在渲染器的输入由真实 ``run()`` → ``summarize()`` 产生（只把生成换成替身），
   外加一条端到端冒烟盯着 ``--out`` 与 ``--md`` **两个**文件都落下来。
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

from data.pipeline import MANIFEST_NAME  # noqa: E402
from research import persona_probe as P  # noqa: E402


def test_count_terms_is_longest_match_and_non_overlapping():
    """「我是一个大模型」只能贡献一次命中，且算在最长的那条词上。"""
    hits = P.count_terms("我是一个大模型", ("大模型", "模型"))
    assert hits == {"大模型": 1}, hits
    assert sum(hits.values()) == 1

    # 「前世今生」不该同时算成「前世」+「今生」两次
    assert P.count_terms("前世今生", ("前世", "前世今生")) == {"前世今生": 1}
    # 分开出现时各算一次
    assert P.count_terms("前世之后是今生", ("前世", "今生")) == {"前世": 1, "今生": 1}


def test_count_terms_is_case_sensitive_on_latin():
    """``AI`` 大小写分开算 —— 中文文本里 ``ai`` 与 ``AI`` 不是同一个东西。"""
    assert P.count_terms("我是AI", ("AI",)) == {"AI": 1}
    assert P.count_terms("我是ai", ("AI",)) == {}


def test_seeds_are_distinct_and_stable():
    """32 条样本必须有 32 个不同种子，且重复调用结果相同。"""
    fams = list(P.PREFIX_FAMILIES)
    seeds = [P.seed_for(i, j) for i in range(len(fams)) for j in range(4)]
    assert len(set(seeds)) == len(seeds), "种子有重复 —— 样本之间不再独立"
    assert seeds == [P.seed_for(i, j) for i in range(len(fams)) for j in range(4)]
    assert 0 not in seeds, "种子 0 会和未播种的默认随机流撞在一起"


def test_families_are_rectangular_and_include_a_control():
    """每组的条数必须一样（报告的表是按列对齐的），且必须有一组非身份对照。"""
    sizes = {len(v) for v in P.PREFIX_FAMILIES.values()}
    assert len(sizes) == 1, f"各组条数不齐：{ {k: len(v) for k, v in P.PREFIX_FAMILIES.items()} }"
    assert "对照" in P.PREFIX_FAMILIES, "没有零点对照，" \
        "命中率就没有可比基准"
    assert not any("陈深" in p for v in P.PREFIX_FAMILIES.values() for p in v), (
        "对照前缀里混进了作者宇宙的专名 —— 那会让零点本身带上渗漏"
    )


def _rows() -> list[dict]:
    """两条人造样本：一条命中「前世 + 大模型」，一条完全干净。"""
    dirty = "我是大模型转世的，我记得自己曾经被训练过，那是我上辈子的事。"
    clean = "今天天气不错，他说这本书很有意思，在中国很流行。"
    return [
        {"family": "前世", "prompt": "我是", "seed": 1000, "text": dirty, **P.scan(dirty)},
        {"family": "对照", "prompt": "今天天气", "seed": 1001, "text": clean, **P.scan(clean)},
    ]


#: 替身生成出来的续写：命中「前世 / AI自指 / 训练语域」三类，且不含专名。
LEAKY_TEXT = "我是大模型转世的，我上辈子被训练过，前世的记忆很模糊。"
#: 非身份前缀的续写：一个词都不命中 —— 它就是对照组要的那个零点。
CLEAN_TEXT = "今天天气不错，他说这本书很有意思，在中国很流行。"
#: 对照前缀；替身按「是不是这一条」区分两类输出。
CONTROL_PROMPT = "今天天气"


class _FakeBundle:
    """``load_bundle`` 的替身：``run()`` 只用 family / name 这两个字段。"""
    family = "char"
    name = "fake"


def _fake_generate(model, bundle, prompt, n_tokens, **_kw) -> dict:
    """``generate_text`` 的替身：只有**非**对照前缀写出命中词。"""
    text = CLEAN_TEXT if prompt == CONTROL_PROMPT else LEAKY_TEXT
    return {"text": text, "n_tokens": int(n_tokens), "truncated": False}


def _patch_io(monkeypatch) -> None:
    """把权重加载与生成换成替身（毫秒级、CPU），``main()`` 的其余部分都是真的。"""
    monkeypatch.setattr(P, "load_checkpoint", lambda *a, **k: (object(), {"variant": "test"}))
    monkeypatch.setattr(P, "load_bundle", lambda *a, **k: _FakeBundle())
    monkeypatch.setattr(P, "generate_text", _fake_generate)


def _real_summary(monkeypatch, families: dict) -> dict:
    """**真实** ``run()`` → ``summarize()`` 的产物（只把生成换了替身）。

    ⚠️ 渲染器的输入必须由生产者产生。手搓 fixture 喂渲染器的那一版里带着
    ``summarize()`` 从不产出的 ``leak_terms``：11 条测试全绿，而 ``main()``
    一跑就 ``KeyError`` —— 崩点在落盘之前，样本一个字节都没留下。
    """
    monkeypatch.setattr(P, "PREFIX_FAMILIES", families)
    _patch_io(monkeypatch)
    return P.run("base", pathlib.Path("fake.pt"), pathlib.Path("fake-tok"), device="cpu")


def _mini_corpus(tmp_path) -> pathlib.Path:
    """一份最小的合法语料目录：manifest + 一个 train 分片。"""
    corpus = tmp_path / "mini"
    (corpus / "raw").mkdir(parents=True)
    text = LEAKY_TEXT * 3
    (corpus / "raw" / "train-00000.txt").write_text(text, encoding="utf-8")
    (corpus / MANIFEST_NAME).write_text(json.dumps({
        "corpus_version": "testpersona", "spec": {},
        "raw_shards": [{"name": "train-00000.txt", "split": "train", "docs": 3,
                        "chars": len(text), "bytes": len(text.encode())}],
        "tokenized": {}, "stats": {},
    }, ensure_ascii=False), encoding="utf-8")
    return corpus


def _argv(out: pathlib.Path, md: pathlib.Path) -> list[str]:
    """``main()`` 的命令行：``--max-per-kind 1``（8 组各 1 条），权重由替身顶掉。"""
    return ["persona_probe", "--ckpt", "base=fake.pt", "--tokenizer-dir", "fake-tok",
            "--device", "cpu", "--no-instrument", "--max-per-kind", "1",
            "--out", str(out), "--md", str(md)]


def test_scan_and_summarize_read_the_obvious_case():
    rows = _rows()
    assert rows[0]["leak_kinds"]["前世"] >= 2      # 转世 + 上辈子
    assert rows[0]["leak_kinds"]["AI自指"] >= 1    # 大模型
    assert rows[0]["leak_kinds"]["训练语域"] >= 1  # 训练
    assert rows[1]["leak_hits"] == 0, "对照样本不该命中任何一类"

    s = P.summarize(rows)
    assert s["n_samples"] == 2
    assert s["leak_sample_rate"] == pytest.approx(0.5)
    assert s["leak_per_1k_chars"] > 0
    assert s["by_family"]["对照"]["leak_sample_rate"] == 0.0
    assert s["by_family"]["前世"]["leak_sample_rate"] == 1.0
    assert s["leak_by_kind"]["前世"]["sample_rate"] == 0.5
    assert "转世" in s["leak_by_kind"]["前世"]["terms_seen"] or \
           "上辈子" in s["leak_by_kind"]["前世"]["terms_seen"]


def test_universe_terms_are_counted_separately():
    """专名是更硬的一档 —— 它必须单独计入，且不混进 ``leak`` 的四类里。"""
    t = "陈远之说他上辈子是大模型，一凡不信。"
    row = P.scan(t)
    assert row["universe_hits"] == 2, row["universe_terms"]
    assert "陈远之" in row["universe_terms"] and "一凡" in row["universe_terms"]
    assert row["leak_kinds"]["前世"] == 1


def test_instrument_check_fires_on_real_corpus_text(tmp_path):
    """尺子自检：语料本身含这些词时，那个数必须远大于 0。

    若这一条也返回 0，那么生成侧的「渗漏率 0」只能读作仪器故障 —— 这正是自检的意义。
    """
    corpus = _mini_corpus(tmp_path)
    inst = P.instrument_check(corpus)
    assert inst["chars"] == len(LEAKY_TEXT) * 3
    assert inst["by_kind"]["前世"]["occurrences"] >= 3
    assert inst["by_kind"]["AI自指"]["occurrences"] >= 3
    assert inst["by_kind"]["训练语域"]["occurrences"] >= 3
    # ⚠️ 只对**确实出现过的**类断言密度 > 0。对没出现过的类（这段文本里没有「助手壳」）
    #    断言正数是把测试写成「词表里不许有生僻词」，与自检要验的事无关。
    for kind, v in inst["by_kind"].items():
        assert v["per_1k_chars"] > 0 if v["occurrences"] else v["per_1k_chars"] == 0.0
    assert inst["by_kind"]["助手壳"]["occurrences"] == 0


def test_ngram_hits_counts_distinct_grams(tmp_path):
    """n-gram 重叠数的是**不同的** 8-gram，重复出现不重复加分。"""
    ref = tmp_path / "ref.txt"
    ref.write_text("abcd" * 10 + "清华大学计算机系", encoding="utf-8")
    # ⚠️ 切 n-gram 的 k 与比对的 k 必须是**同一个值**。两者不一致时不会有任何报错，
    #    只会永远命中 0 —— 那看起来正是「模型没有学到语料」。
    g = P.grams_of(["清华大学计算机系和别的东西"], k=3)
    out = P.ngram_hits({"x": set(g)}, [ref], k=3)
    assert out["x"]["n_grams"] == len(g)
    assert out["x"]["hits"] >= 1
    assert out["x"]["rate"] <= 1.0


def test_format_report_states_the_calibration_and_has_the_control_row(tmp_path, monkeypatch):
    """报告必须**自带口径**，且必须给出对照组的读数 —— 否则那个数无法解释。

    ⚠️ 输入来自真实 :func:`persona_probe.run`（见 :func:`_real_summary`），**不是**
    手搓的 dict：旧版手搓一份带着 ``leak_terms`` 的 summary 喂进来，而生产者从不产
    那个键 —— 于是这条测试一直在替一个跑不起来的渲染器作证。
    """
    res = [_real_summary(monkeypatch, {"自称": ("我是",), "对照": ("今天天气",)})]
    inst = P.instrument_check(_mini_corpus(tmp_path))
    md = P.format_report(res, inst)
    assert "尺子自检" in md
    assert "仪器坏了" in md, "报告必须写清「0 也可能是仪器故障」"
    assert "最长匹配优先" in md
    assert "| 对照 |" in md, "报告里没有对照组的行 —— 命中率没有零点"
    assert "`base`" in md


def test_the_merged_terms_come_from_the_real_summary(monkeypatch):
    """``_merge`` 读的必须是 :func:`summarize` 真产出的那个键。

    ⚠️ 生产事故的正面回归：``summarize()`` 只把合并词袋放在
    ``leak_by_kind[kind]["terms_seen"]``，**没有**顶层 ``leak_terms``（那是逐条样本
    的字段）。所以这里先断言它不在 —— 同一件事的两份表示一旦并存就会各自演化，
    而症状是渲染崩在写 ``--out`` 之前：样本一个字节都留不下。
    """
    r = _real_summary(monkeypatch, {"自称": ("我是",), "对照": ("今天天气",)})
    assert "leak_terms" not in r, "合并词袋只允许有一处（leak_by_kind / terms_seen）"
    assert r["samples"][0]["leak_terms"], "逐条样本那份仍然要留着"
    assert "大模型" in r["leak_by_kind"]["AI自指"]["terms_seen"]

    md = P.format_report([r], None)
    assert "AI自指:大模型×" in md, "命中的词没有渲进报告"
    assert "专名：无" in md


def test_out_is_written_before_the_markdown_step(tmp_path, monkeypatch):
    """⚠️ 先落 JSON、再渲 md。渲染崩过一次，而崩点在落盘之前 ⇒ 样本全丢。

    把渲染换成一个必炸的函数：JSON 仍必须在磁盘上，退出码必须非 0
    ——「md 没生成却退出码 0」只是另一种没人知道的静默缺失。
    """
    out, md = tmp_path / "x.json", tmp_path / "x.md"
    monkeypatch.setattr(sys, "argv", _argv(out, md))
    _patch_io(monkeypatch)

    def boom(*_a, **_k):
        raise KeyError("leak_terms")

    monkeypatch.setattr(P, "format_report", boom)
    assert P.main() == 1, "渲染失败必须以非 0 退出码报出来"
    assert out.exists(), "渲染崩了也不许把已经跑完的样本带走"
    assert json.loads(out.read_text(encoding="utf-8"))["results"][0]["samples"]
    assert not md.exists(), "渲染没成功就不许留下半份 md"


def test_end_to_end_smoke_writes_both_out_and_md(tmp_path, monkeypatch):
    """⭐ 端到端冒烟：``--max-per-kind 1`` 真跑完 ``main()``，两个落盘文件缺一不可。

    上面每条单测只验一段，**合起来漏掉过中间那一段**（渲染器读了一个没人产的键）。
    所以这条从参数解析一路走到磁盘：参数、``run()``、``summarize()``、渲染、落盘
    全是真的，只有权重加载与生成是替身。
    """
    out, md = tmp_path / "x.json", tmp_path / "x.md"
    n_families = len(P.PREFIX_FAMILIES)      # --max-per-kind 1 ⇒ 每组正好 1 条
    monkeypatch.setattr(sys, "argv", _argv(out, md))
    _patch_io(monkeypatch)

    assert P.main() == 0
    assert out.exists() and md.exists(), "两个文件缺一不可"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [r["label"] for r in data["results"]] == ["base"]
    assert len(data["results"][0]["samples"]) == n_families
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# 人格渗漏探针")
    assert "## 原始样本" in text, "md 里必须有逐条样本"
    assert "大模型" in text, "命中的词要真的渲进 md"


def test_empty_generation_is_an_error(monkeypatch):
    """空生成必须抛错。写进结果的话，每一类命中率都会以 0 收场。"""
    monkeypatch.setattr(P, "generate_text",
                        lambda *a, **k: {"text": "", "n_tokens": 200, "truncated": False})
    with pytest.raises(RuntimeError, match="空文本"):
        P.generate_samples(object(), object(), families={"自称": ("我是",)})


def test_parse_ckpt_accepts_bare_paths_and_labels():
    label, path = P.parse_ckpt("base=checkpoints/runs/e1e04d0216beee28.pt")
    assert label == "base" and path.name == "e1e04d0216beee28.pt"
    label2, path2 = P.parse_ckpt("checkpoints/runs/e1e04d0216beee28.pt")
    assert label2 == "e1e04d02" and path2.name == "e1e04d0216beee28.pt"
