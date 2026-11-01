"""验证集窗口方差工具的守卫。

这个模块存在的理由是论文里**唯一一个承认没量过**的误差项（§6.1 末尾：
BPB 的 t 是上界，因为窗口抽样项没测）。所以它的正确性标准很具体：

* 窗口用**分数**指定 —— 不同分词器的第 k 组窗口必须覆盖同一段文本，
  否则「配对差」是假的，量出来的不是「没抵消掉的那部分」而是「两段无关文本的差」；
* 评测口径必须与 `runner.evaluate` 一致（NLL 求和 + 按 token 的字节数累加），
  否则算出的 BPB 与结果文件里的值不可比 —— 而这个模块的全部意义就是与它们比。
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
import torch  # noqa: E402

from data.pipeline import MANIFEST_NAME, TokenizedCorpus, stage_tokenize  # noqa: E402
from research import eval_windows as EW  # noqa: E402
from research import qualitative as Q  # noqa: E402

TRAIN = "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。\n\n长江是中国最长的河流。" * 40
VAL = "北京是中国的首都。\n\n上海在长江入海口。汉字有几万个。" * 20


def _mini_corpus(root: pathlib.Path) -> pathlib.Path:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    infos = []
    for name, split, text in (("train-00000.txt", "train", TRAIN),
                              ("val-00000.txt", "val", VAL)):
        (raw / name).write_text(text, encoding="utf-8")
        infos.append({"name": name, "split": split, "docs": text.count("\n\n") + 1,
                      "chars": len(text), "bytes": len(text.encode("utf-8"))})
    (root / MANIFEST_NAME).write_text(
        json.dumps({"corpus_version": "testwin", "spec": {"source": "test"},
                    "raw_shards": infos, "tokenized": {}, "stats": {}},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    return root


def test_fractions_are_inside_the_stream_and_ordered():
    """所有分数必须在 (0,1) 且抖动后仍**保持顺序**。

    顺序若被打破，「第 k 个窗口」在不同组之间就不再对应同一段文本的同一位置，
    配对差也就失去意义。
    """
    sets_ = EW.window_fractions(n_sets=5, n_windows=16, seed=1)
    assert len(sets_) == 5 and all(len(s) == 16 for s in sets_)
    for s in sets_:
        assert all(0.0 < f < 1.0 for f in s), "有分数跑出流外"
        assert s == sorted(s), "抖动打破了窗口顺序"
    assert sets_[0] == sorted(sets_[0])
    # 不同组必须真的不同（否则「抽样」是假的）
    assert any(a != b for a, b in zip(sets_[0], sets_[1]))


def test_starts_from_fractions_stay_inside_bounds():
    starts = EW.starts_from_fractions(length=1000, seq_len=100, fractions=[0.0, 0.5, 1.0])
    assert min(starts) >= 0 and max(starts) <= 1000 - 100 - 1
    with pytest.raises(ValueError):
        EW.starts_from_fractions(length=50, seq_len=100, fractions=[0.5])


def test_evaluate_matches_the_runner_accounting(tmp_path):
    """口径一致性：同一模型、同一窗口，本模块与 runner 的算法必须给出同一个 BPB。

    这里手工按 runner.evaluate 的写法重算一遍作对照 —— 口径不一致时，
    量出来的 σ_w 与结果文件里的 BPB 根本不同源。
    """
    corpus = _mini_corpus(tmp_path / "mini")
    stage_tokenize(corpus, "char")
    tc = TokenizedCorpus(corpus, "char")
    tokens = tc.load_dtype("val")
    byte_table = tc.byte_lengths()

    from models.gpt import GPT, GPTConfig
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=int(byte_table.numel()), n_layer=1, n_head=1,
                    n_embd=32, block_size=64)
    model = GPT(cfg).eval()

    starts = EW.starts_from_fractions(len(tokens), 32, [0.1, 0.5, 0.9])
    nll, n_byte = EW.evaluate_starts(model, tokens, starts, 32, byte_table,
                                     torch.device("cpu"), use_amp=False)
    # 独立重算（照抄 runner.evaluate 的写法）
    import torch.nn.functional as F
    want_nll, want_byte = 0.0, 0
    with torch.no_grad():
        for s in starts:
            xb = tokens[s:s + 32].unsqueeze(0).long()
            yb = tokens[s + 1:s + 32 + 1].unsqueeze(0).long()
            logits, _ = model(xb)
            want_nll += float(F.cross_entropy(logits[0].float(), yb[0], reduction="sum"))
            want_byte += int(byte_table[yb[0]].sum())
    assert abs(nll - want_nll) < 1e-3, f"NLL 口径不一致：{nll} vs {want_nll}"
    assert n_byte == want_byte, f"字节数口径不一致：{n_byte} vs {want_byte}"


def test_evaluate_variant_reports_one_bpb_per_set(tmp_path):
    """端到端（CPU、随机权重）：K 组窗口 → K 个 BPB，且结构可被下游消费。"""
    corpus = _mini_corpus(tmp_path / "mini")
    stage_tokenize(corpus, "char")
    tc = TokenizedCorpus(corpus, "char")
    vocab = int(tc.byte_lengths().numel())

    from models.gpt import GPT, GPTConfig
    torch.manual_seed(0)
    ck = tmp_path / "ck.pt"
    torch.save({"model": GPT(GPTConfig(vocab_size=vocab, n_layer=1, n_head=1,
                                       n_embd=32, block_size=64)).state_dict(),
                "config": {"vocab_size": vocab, "n_layer": 1, "n_head": 1,
                           "n_embd": 32, "block_size": 64},
                "meta": {"variant": "char", "tokenizer_name": "char",
                         "tokenizer_spec": "char"}}, ck)

    res = EW.evaluate_variant(corpus, ck, "char", EW.window_fractions(3, 4), 4, 32,
                              torch.device("cpu"))
    assert res["variant"] == "char"
    assert len(res["bpb_per_set"]) == 3
    assert all(b > 0 for b in res["bpb_per_set"])
    assert res["mean"] > 0 and res["sd_across_sets"] >= 0

    # 随机权重的模型 BPB ≈ log2(词表)，与「按字节算」的差异正是 BPB 的定义
    assert 0.5 < res["mean"] < 60


def test_tokenizer_dir_name_prefers_the_recorded_name(tmp_path):
    """目录名解析：优先用 meta 里记下的产物名，且**不受 pad 是否为空影响**。

    这里修过一个运算符优先级陷阱：`a or b if pad else c` 会解析成
    `(a or b) if pad else c`，于是 pad 为空时 tokenizer_name 被丢掉。
    对当前实验恰好没事（都带 pad），但那属于「恰好对了」。
    """
    assert EW.tokenizer_dir_name({"tokenizer_name": "char-pad32000",
                                  "tokenizer_spec": "char", "vocab_pad": 32000}) \
        == "char-pad32000"
    # pad 缺失时也必须保留记下来的名字
    assert EW.tokenizer_dir_name({"tokenizer_name": "char-pad32000",
                                  "tokenizer_spec": "char"}) == "char-pad32000"
    # 没有 tokenizer_name 时才回退到按 spec/pad 拼
    assert EW.tokenizer_dir_name({"tokenizer_spec": "byte", "vocab_pad": 32000}) \
        == "byte-pad32000"
    assert EW.tokenizer_dir_name({"tokenizer_spec": "byte"}) == "byte"


def test_tokenizer_dir_name_recovers_from_a_mismatched_artifact(tmp_path):
    """meta 里的名字与磁盘目录不一致时，必须按**实有目录**校正。

    ⚠️ 这不是假想：`bpe-32000` 的自然词表恰好等于补齐目标 32000，于是 `pad_vocab`
    当时提前返回、名字没加后缀；而目录名来自**探针**（词表只有几百，恒加后缀）。
    结果目录叫 `bpe-32000-pad32000`、meta 里叫 `bpe-32000`。危害不是报错，而是
    `eval_windows` / `qualitative` **安静地**把六个变体全判成「checkpoint 缺失」——
    rc 仍然是 0。根因已在 `pad_vocab` 修掉，但磁盘上已有的产物不会自己改名。
    """
    root = tmp_path / "wiki-330m"
    (root / "tokenized-3b93269852cf" / "bpe-32000-pad32000").mkdir(parents=True)
    (root / "tokenized-3b93269852cf" / "char-pad32000").mkdir(parents=True)

    meta = {"tokenizer_name": "bpe-32000", "tokenizer_spec": "bpe-32000",
            "vocab_pad": 32000}
    # 不带 corpus：保持旧行为（只按 meta 记的名字）
    assert EW.tokenizer_dir_name(meta) == "bpe-32000"
    # 带了 corpus：按实有目录校正到带后缀的那个
    assert EW.tokenizer_dir_name(meta, root) == "bpe-32000-pad32000"
    # 名字本来就对时不该被改动
    ok = {"tokenizer_name": "char-pad32000", "tokenizer_spec": "char", "vocab_pad": 32000}
    assert EW.tokenizer_dir_name(ok, root) == "char-pad32000"


def test_resolve_checkpoint_finds_the_local_copy(tmp_path, monkeypatch):
    """训练在云上、分析在本地时，必须按**文件名**把 checkpoint 找回来。

    ⚠️ 实测踩过：结果行里存的是 `/root/autodl-tmp/.../runs/<id>.pt`，在 Windows 上
    解析成 `\\root\\autodl-tmp\\...`，`is_file()` 为假 —— 于是本地跑 qualitative，
    六个臂全被判「缺失」，而它照样吐出一份看起来正常的报告。
    """
    from research.qualitative import resolve_checkpoint

    fake_ckpt = tmp_path / "checkpoints" / "runs" / "abc123.pt"
    fake_ckpt.parent.mkdir(parents=True)
    fake_ckpt.write_bytes(b"x")
    monkeypatch.setattr(Q, "PROJECT", tmp_path, raising=False)

    remote_style = "/root/autodl-tmp/Training-a-transformer-from-scratch/checkpoints/runs/abc123.pt"
    assert resolve_checkpoint(remote_style) == fake_ckpt
    # 原路径真的存在时行为不变（同机分析）
    assert resolve_checkpoint(str(fake_ckpt)) == fake_ckpt
    # 找不到就返回 None，由调用方写成产物里的一条说明，而不是静默跳过
    assert resolve_checkpoint("C:/nope/zzz.pt") is None


def test_corrected_t_inflates_the_error_bar(tmp_path):
    """把窗口项加进两两比较后，t 必须**变小**（误差棒变大）。

    这是这个模块存在的全部意义：论文里每个 loss 的 t 都是上界。
    定向判据：修正后的 |t| 一定 ≤ 修正前；窗口项越大，降得越多。
    另外，seed 不足时必须明确报「算不出」，不能悄悄按 0 处理 ——
    那会把「无法判定」伪装成「已判定」。
    """
    rows = ([{"variant": "a", "val_bpb": v} for v in (2.00, 2.10, 1.95)]
            + [{"variant": "b", "val_bpb": v} for v in (2.50, 2.60, 2.45)])
    paired = {"a|b": {"sd_paired": 0.05, "delta_mean": -0.5}}
    got = EW.corrected_pair_tests(rows, paired)["a|b"]
    assert got["available"] is True
    # ⚠️ 比的是**绝对值**：Δ 为负时，加窗口项会让带符号的 t 变大（−8.0 → −6.3），
    #    而它表达的其实是「|t| 变小」。第一版就写成了带符号比较，测试直接报
    #    「加了窗口项 t 反而变大了」—— 报错信息本身把我引向了正确的判据。
    assert abs(got["t_with_window"]) < abs(got["t_seed_only"]), "加了窗口项 |t| 反而变大了？"
    assert got["inflation"] > 1.0
    assert abs(got["se_total"] ** 2
               - (got["se_seed"] ** 2 + 0.05 ** 2)) < 1e-12, "SE 合成不对"

    # 只有 1 个 seed → 明确不可用
    one = [{"variant": "a", "val_bpb": 2.0}, {"variant": "b", "val_bpb": 2.5}]
    bad = EW.corrected_pair_tests(one, paired)["a|b"]
    assert bad["available"] is False and "seed 不足" in bad["reason"]

    """配对报告必须给出符号稳定性 —— 它是「这个差是否真的稳定」的直观判据。

    两种情形都要能认出来：
      * 常数偏移（差与窗口无关）→ SD=0，且符号稳定；
      * 符号翻转 → sign_stable 为假 —— 那意味着「谁更好」取决于抽到哪组窗口。
    """
    a = {"bpb_per_set": [2.0, 2.1, 1.9], "mean": 2.0}
    b_const = {"bpb_per_set": [2.5, 2.6, 2.4], "mean": 2.5}   # 差恒为 −0.5
    rep = EW.paired_report({"x": a, "y": b_const})["x|y"]
    assert abs(rep["delta_mean"] + 0.5) < 1e-9
    assert rep["sd_paired"] == 0.0, "常数偏移下配对 SD 应为 0"
    assert rep["sign_stable"] is True

    b_noisy = {"bpb_per_set": [2.6, 2.4, 2.5], "mean": 2.5}   # 差在变
    rep2 = EW.paired_report({"x": a, "y": b_noisy})["x|y"]
    assert rep2["sd_paired"] > 0
    assert rep2["sign_stable"] is True

    b_flip = {"bpb_per_set": [1.5, 2.5, 1.95], "mean": 2.0}
    rep3 = EW.paired_report({"x": a, "y": b_flip})["x|y"]
    assert rep3["sign_stable"] is False, "符号翻转必须被标出来"


def test_paired_report_flags_sign_stability_placeholder():
    pass
