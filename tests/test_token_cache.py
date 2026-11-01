"""磁盘分词化缓存（``data.pipeline.stage_tokenize`` ←→ ``research.runner.load_tokens``）的测试。

为什么值得单独测
----------------
这条路径是**放大语料的第一号阻塞项**（P0-4）。在此之前 ``load_tokens`` 在内存里
``encode`` 整段语料，实测 330M 字语料下单进程峰值约 14 GB，4 个 ``--shard`` 并行
就是 56 GB；而且缓存活在进程里，抢占回收一次就要重付那 2.5–4 小时。

所以这里盯三件事：

1. **走的是磁盘缓存**，不是内存路径（否则前面所有收益都不存在）；
2. **dtype 是 uint16 而非 int64**（826M token 的差别是 1.65 GB vs 6.6 GB）；
3. **字节守恒仍然成立** —— 逐分片编码与「整段编码」在分片边界上可能少一个 merge，
   但 :mod:`research.bpb` 的分母是 token 的字节数之和，只要守恒成立，BPB 就不受影响。
   这一条必须被断言，不能靠推断。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from data.pipeline import MANIFEST_NAME, TokenizedCorpus, stage_tokenize
from data.tokenizers import TokenizerBundle

TRAIN_A = "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。"
TRAIN_B = "长江是中国最长的河流。\n\n汉字有几万个，常用的只有几千个。"
VAL = "北京是中国的首都。\n\n上海在长江入海口。"


def _make_corpus(root: Path, *, with_manifest: bool = True) -> Path:
    """手工造一个最小的目录语料（不调 stage_sample，避免测试依赖网络/采样逻辑）。"""
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    shards = [("train-00000.txt", "train", TRAIN_A), ("train-00001.txt", "train", TRAIN_B),
              ("val-00000.txt", "val", VAL)]
    infos = []
    for name, split, text in shards:
        (raw / name).write_text(text, encoding="utf-8")
        infos.append({
            "name": name, "split": split, "docs": text.count("\n\n") + 1,
            "chars": len(text), "bytes": len(text.encode("utf-8")),
        })
    if with_manifest:
        (root / MANIFEST_NAME).write_text(
            json.dumps({
                "corpus_version": "test0001",
                "spec": {"source": "test", "tier": "main"},
                "raw_shards": infos,
                "tokenized": {},
                "stats": {},
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return root


@pytest.fixture
def corpus(tmp_path):
    return _make_corpus(tmp_path / "mini")


def test_stage_tokenize_writes_uint16_artifact(corpus):
    entry = stage_tokenize(corpus, "char")

    assert entry["dtype"] == "uint16", "词表 23k 以内应落 uint16，不是 int64"
    tc = TokenizedCorpus(corpus, "char")
    assert tc.dir.is_dir()
    assert (tc.dir / "tokenizer" / "tokenizer.json").exists(), "分词器本身也要落盘"
    assert tc.entry["totals"]["train_tokens"] > 0


def test_load_dtype_preserves_uint16(corpus):
    stage_tokenize(corpus, "char")
    tc = TokenizedCorpus(corpus, "char")

    raw = tc.load_dtype("train")
    assert raw.dtype == torch.uint16, f"应保留落盘 dtype，实际 {raw.dtype}"
    # load() 是给它保留的 int64 便捷入口
    assert tc.load("train").dtype == torch.int64
    assert torch.equal(tc.load("train").to(torch.uint16), raw)


def test_load_tokens_uses_disk_cache(corpus, monkeypatch):
    """关键：load_tokens 必须走磁盘缓存，而不是退化成内存整段编码。"""
    import research.runner as R

    R._TOKEN_CACHE.clear()
    cfg = {
        "data": {"corpus": str(corpus), "tokenizer": "char", "val_frac": 0.0},
    }
    loaded = R.load_tokens(cfg)

    assert loaded.train_ids.dtype == torch.uint16, "主存 token 流应是 uint16"
    assert loaded.tokenizer_info["token_source"].startswith(str(corpus)), (
        "token_source 指向磁盘产物目录，说明走了缓存"
    )
    assert loaded.tokenizer_info["token_source"] != "in-memory"
    assert len(loaded.train_text) > 0 and len(loaded.val_text) > 0


def test_load_tokens_autobuilds_when_missing(corpus):
    """产物不存在时应自动构建，而不是报错或退回内存路径。"""
    import research.runner as R

    R._TOKEN_CACHE.clear()
    tc_dir = corpus / "tokenized-test0001"
    assert not tc_dir.exists()

    cfg = {"data": {"corpus": str(corpus), "tokenizer": "byte", "val_frac": 0.0}}
    loaded = R.load_tokens(cfg)

    assert tc_dir.is_dir(), "自动构建应落盘"
    assert loaded.vocab_size == 257
    assert loaded.train_ids.dtype == torch.uint16


def test_cached_tokens_conserve_bytes(corpus):
    """逐分片编码后，token 的字节数之和必须等于原文的字节数。

    这是 BPB 分母的正确性依据。分片边界上可能少一次 merge（于是 token 数略有不同），
    但字节守恒**不受影响** —— 两个 token 顶一个用，字节加起来还是那些。
    因此这条能且必须精确成立。
    """
    from data.pipeline import CorpusManifest

    manifest = CorpusManifest(**json.loads((corpus / MANIFEST_NAME).read_text(encoding="utf-8")))
    for spec in ("char", "byte"):
        stage_tokenize(corpus, spec)
        tc = TokenizedCorpus(corpus, spec)
        bundle = TokenizerBundle.load(tc.dir / "tokenizer")
        table = bundle.byte_lengths()

        for split, key in (("train", "train"), ("val", "val")):
            ids = tc.load_dtype(split)
            got = int(table[ids.long()].sum())
            want = int(tc.entry["totals"][f"{key}_bytes"])
            assert got == want, (
                f"[{spec}/{split}] 字节守恒失败：{got} != {want}\n"
                f"  这会让 BPB 的分母出错，必须查清。"
            )


def test_second_load_tokens_call_is_cached(corpus):
    """同一进程内重复调用应命中内存缓存（不重复读盘）。"""
    import research.runner as R

    R._TOKEN_CACHE.clear()
    cfg = {"data": {"corpus": str(corpus), "tokenizer": "char", "val_frac": 0.0}}
    first = R.load_tokens(cfg)
    second = R.load_tokens(cfg)
    assert first is second, "应命中 _TOKEN_CACHE，返回同一对象"


def test_read_split_text_joins_shards(corpus):
    import research.runner as R

    text = R._read_split_text(corpus, "train")
    # 两个 train 分片按名字排序后以空行相连
    assert text == f"{TRAIN_A}\n\n{TRAIN_B}"
    assert R._read_split_text(corpus, "val") == VAL


def test_non_pipeline_dir_falls_back_with_warning(tmp_path, capsys):
    """没有 manifest 的目录语料应退回内存路径，并**明确报警**而不是静默变慢。"""
    import research.runner as R

    root = _make_corpus(tmp_path / "nomanifest", with_manifest=False)
    R._TOKEN_CACHE.clear()
    cfg = {"data": {"corpus": str(root), "tokenizer": "char", "val_frac": 0.0}}
    loaded = R.load_tokens(cfg)

    err = capsys.readouterr().out
    assert "未走磁盘分词化缓存" in err
    assert loaded.tokenizer_info["token_source"] == "in-memory"
    assert loaded.train_ids.dtype == torch.int64


def test_load_tokenized_returns_none_without_manifest(tmp_path):
    import research.runner as R

    root = _make_corpus(tmp_path / "nm", with_manifest=False)
    assert R._load_tokenized(root, "char") is None


# ---------------------------------------------------------------------------
# 产物完整性：manifest 与磁盘不一致时必须能自愈
# ---------------------------------------------------------------------------
# 这一组来自一次真实的链路中断：pilot-smoke 的 char 跑通、byte 直接崩，
# 报的是 `Exception: 系统找不到指定的路径。 (os error 3)`。
# 根因是 manifest 里登记着 byte（vocab_size 257），而磁盘上那个目录已经不在了 ——
# `_load_tokenized` 只信 manifest 就跳过重建，然后崩在 Tokenizer.from_file 上，
# 而且**重跑多少次都一样**。
#
# 对抢占式实例来说这是要命的：runbook 承诺「被回收后重跑同一命令即可续上」，
# 而这条承诺的前提正是这里能分出「做完了」和「做了一半」。
def _manifest(corpus: Path):
    from data.pipeline import CorpusManifest

    return CorpusManifest(**json.loads((corpus / MANIFEST_NAME).read_text(encoding="utf-8")))


def test_complete_artifact_reports_no_problems(corpus):
    from data.pipeline import staged_artifact_problems

    stage_tokenize(corpus, "char")
    assert staged_artifact_problems(corpus, _manifest(corpus), "char") == []
    assert staged_artifact_problems(corpus, _manifest(corpus), "byte") == [
        "manifest 中没有 'byte' 的登记"
    ]


def test_deleted_artifact_is_detected(corpus):
    """本组测试要防的那个真实故障：目录被删，manifest 还登记着。"""
    import shutil

    from data.pipeline import staged_artifact_problems

    stage_tokenize(corpus, "char")
    shutil.rmtree(corpus / "tokenized-test0001" / "char")

    problems = staged_artifact_problems(corpus, _manifest(corpus), "char")
    assert problems, "产物已被删除，却报告完整 —— 这正是线上崩掉的那个场景"
    assert any("不存在" in p for p in problems), problems


def test_empty_directory_is_not_a_complete_artifact(corpus):
    """被杀在 `mkdir` 之后、写文件之前会留下空目录。

    旧代码只判断 `out_dir.exists()`，于是永久跳过重建、跑在半成品上。
    """
    from data.pipeline import staged_artifact_problems

    d = corpus / "tokenized-test0001" / "char"
    d.mkdir(parents=True)
    assert d.exists()

    problems = staged_artifact_problems(corpus, _manifest(corpus), "char")
    assert problems, "空目录被判为完整产物"
    assert any("登记" in p or "分词器" in p for p in problems), problems


def test_truncated_shard_is_detected(corpus):
    """被截断的分片（断电/被杀的典型痕迹）必须认出来，不能只看「文件在不在」。"""
    from data.pipeline import staged_artifact_problems

    entry = stage_tokenize(corpus, "char")
    shard = corpus / "tokenized-test0001" / "char" / entry["shards"][0]["name"]
    original = shard.stat().st_size
    shard.write_bytes(shard.read_bytes()[: original // 2])

    problems = staged_artifact_problems(corpus, _manifest(corpus), "char")
    assert any("大小不符" in p for p in problems), problems


def test_missing_tokenizer_file_is_detected(corpus):
    from data.pipeline import staged_artifact_problems

    stage_tokenize(corpus, "char")
    (corpus / "tokenized-test0001" / "char" / "tokenizer" / "tokenizer.json").unlink()

    problems = staged_artifact_problems(corpus, _manifest(corpus), "char")
    assert any("分词器" in p for p in problems), problems


def test_load_tokens_heals_a_deleted_artifact(corpus):
    """端到端：产物被删后 load_tokens 应**重建**，而不是崩。

    这条是把上面的单元断言钉到真实调用路径上 —— 修好的判据必须真的被
    `_load_tokenized` 用上，否则只是多了个没人调用的函数。
    """
    import shutil

    import research.runner as R

    R._TOKEN_CACHE.clear()
    cfg = {"data": {"corpus": str(corpus), "tokenizer": "byte", "val_frac": 0.0}}
    loaded = R.load_tokens(cfg)
    assert loaded.vocab_size == 257

    # 模拟「产物被删/搬走，manifest 仍登记着」
    shutil.rmtree(corpus / "tokenized-test0001" / "byte")
    assert _manifest(corpus).tokenized.get("byte"), "前置条件：manifest 仍登记着 byte"

    R._TOKEN_CACHE.clear()
    healed = R.load_tokens(cfg)  # 旧代码在这里抛 Exception: os error 3
    assert healed.vocab_size == 257
    assert healed.tokenizer_info["token_source"] != "in-memory", "应重建磁盘产物，而不是退回内存"


def test_stage_tokenize_rebuilds_an_incomplete_artifact(corpus, capsys):
    """stage_tokenize 自己也要能识别半成品；不能只判断目录是否存在。"""
    from data.pipeline import staged_artifact_problems

    d = corpus / "tokenized-test0001" / "char"
    d.mkdir(parents=True)  # 空目录 = 上次被杀在中间

    entry = stage_tokenize(corpus, "char")  # 旧代码在这里直接跳过

    assert entry["totals"]["train_tokens"] > 0
    assert staged_artifact_problems(corpus, _manifest(corpus), "char") == []
    out = capsys.readouterr().out
    assert "不完整" in out, "只在真正重建时才应打印原因；说明它认出了半成品"


# ---------------------------------------------------------------------------
# manifest 并发写：并行预分词会互相抹掉登记
# ---------------------------------------------------------------------------
# 这一组来自上机实测：byte 与 char 并行预分词，char 先完成并登记，
# byte 后完成却拿着**它开始时读到的旧 manifest** 写回，把 char 的登记抹掉了。
# 后果是 char 的产物整整齐齐在磁盘上、manifest 里却没有它 →
# 下次运行判定「没建过」，十几分钟白跑一遍。
def test_stale_snapshot_write_really_loses_data(corpus):
    """先证明这个故障是真的 —— 否则后面的修复测试只是装饰。

    复刻真实时序：读者先拿到快照 → 别人登记了新条目 → 读者拿旧快照写回。
    """
    from dataclasses import asdict

    from data.pipeline import CorpusManifest, update_manifest_entry

    path = corpus / MANIFEST_NAME
    stale = CorpusManifest(**json.loads(path.read_text(encoding="utf-8")))

    # 另一个进程（安全地）登记了 byte
    update_manifest_entry(corpus, "byte", {"tokenizer": "byte"})
    assert "byte" in _manifest(corpus).tokenized

    # 旧写法：拿着 stale 快照改一改，整份写回
    stale.tokenized["char"] = {"tokenizer": "char"}
    path.write_text(json.dumps(asdict(stale), ensure_ascii=False), encoding="utf-8")

    assert "char" in _manifest(corpus).tokenized
    assert "byte" not in _manifest(corpus).tokenized, (
        "这条测试想证明的故障没有复现 —— 前置条件变了，请重新检查"
    )


def test_all_tokenizers_report_the_same_byte_total(corpus):
    """**跨分词器的字节账本必须完全相同。**

    这是 BPB 能跨分词器比较的根基：分母是「token 的字节数之和」。
    只要求各自守恒还不够 —— 若 byte 与 char 的账本对不上，
    两个 BPB 就不是在比同一批文本，整篇论文的主表都会是错的。

    实测（wiki-330m，2026-10-01）六个分词器全部报 840,308,359 字节，
    逐字节相同；本测试把这条钉在最小语料上。
    """
    totals = {}
    for spec in ("byte", "char", "bpe-4000"):
        stage_tokenize(corpus, spec)
        totals[spec] = TokenizedCorpus(corpus, spec).entry["totals"]["bytes"]

    assert len(set(totals.values())) == 1, (
        f"不同分词器报告的语料字节数不一致：{totals}\n"
        f"  BPB 的分母就是它 —— 对不上说明某个分词器漏掉或多算了文本。"
    )
    # 与原始分片文件的实际字节数对账（第三者视角，不信分词产物自己的账本）
    raw = sum(
        (corpus / "raw" / n).stat().st_size
        for n in (p.name for p in (corpus / "raw").iterdir())
    )
    # 分片文件里文档之间还有分隔符，故 raw >= 账本；差额应恰为分隔符数 × 2
    n_docs = sum(
        (corpus / "raw" / p.name).read_text(encoding="utf-8").count("\n\n") + 1
        for p in (corpus / "raw").iterdir()
    )
    n_shards = len(list((corpus / "raw").iterdir()))
    assert raw - next(iter(totals.values())) == (n_docs - n_shards) * 2, (
        "字节账本与分片文件对不上（差额应恰为分片内分隔符数 × 2 字节）"
    )


def test_update_manifest_entry_preserves_the_other_entry(corpus):
    """修复版：登记自己的条目不得抹掉别人的。"""
    from data.pipeline import update_manifest_entry

    update_manifest_entry(corpus, "byte", {"tokenizer": "byte"})
    update_manifest_entry(corpus, "char", {"tokenizer": "char"})

    got = _manifest(corpus).tokenized
    assert set(got) == {"byte", "char"}, f"并发登记被覆盖：{sorted(got)}"
    assert got["char"]["tokenizer"] == "char"


def test_update_manifest_entry_rereads_instead_of_trusting_a_snapshot(corpus):
    """关键是**重新读**：锁只保证互斥，拿旧快照写回照样覆盖别人。"""
    from data.pipeline import update_manifest_entry

    snapshot = _manifest(corpus)          # 读者在 T0 拿到的快照
    update_manifest_entry(corpus, "a", {"tokenizer": "a"})   # T1 别人写入
    update_manifest_entry(corpus, "b", {"tokenizer": "b"})   # T2 我们再写

    assert set(_manifest(corpus).tokenized) == {"a", "b"}
    assert "a" not in snapshot.tokenized, "快照本就不该被就地修改"


def test_parallel_stage_tokenize_registers_both(corpus):
    """端到端：两个分词器真的并行跑，两个条目都要活下来。

    这是上机事故的最小复现。用线程而不是进程，是因为锁的实现对两者都成立
    （fd 各自独立 → 锁互斥），而线程能在测试里快速跑完。
    """
    import threading

    errors: list[BaseException] = []

    def run(tok: str) -> None:
        try:
            stage_tokenize(corpus, tok)
        except BaseException as e:  # noqa: BLE001 - 测试要看到任何异常
            errors.append(e)

    threads = [threading.Thread(target=run, args=(t,)) for t in ("char", "byte")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"并行 stage_tokenize 抛异常：{errors}"
    got = set(_manifest(corpus).tokenized)
    assert {"char", "byte"} <= got, (
        f"并行登记被互相覆盖，只活下来 {sorted(got)} —— 这正是上机时发生的"
    )


def test_file_lock_is_reentrant_across_sequential_uses(corpus):
    """锁用完要释放，否则第二次调用会卡死。"""
    import time

    from data.pipeline import update_manifest_entry

    t0 = time.time()
    for i in range(5):
        update_manifest_entry(corpus, f"tok{i}", {"tokenizer": f"tok{i}"})
    assert time.time() - t0 < 5.0, "连续登记耗时异常，锁可能没释放"
    assert len(_manifest(corpus).tokenized) == 5
