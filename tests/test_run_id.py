"""``make_run_id`` 的测试。

为什么单独测它
--------------
``run_id = sha1(配置 + seed)``，而 ``existing_ids`` 靠它判断「哪些 run 跑过了」。
所以这个哈希的**定义域**决定了「改了配置会不会白跑一遍」。

实测撞到过一次：把 `cost.price_per_gpu_hour` 从 8.0 改成实际租用价 5.59 之后，
pilot-s 的 18 个 run_id **全部变了**。后果不是「哈希变了」这么轻 ——
`existing_ids` 认不出已完成的 run，于是**改一次单价就重跑整个矩阵**，
而那个字段对训练出来的东西毫无影响。

此前这个函数一条测试都没有。
"""

from __future__ import annotations

from research.runner import DEFAULTS, deep_merge, make_run_id


def _cfg(**over):
    return deep_merge(DEFAULTS, over)


def test_run_id_is_deterministic():
    cfg = _cfg()
    assert make_run_id(cfg, 0) == make_run_id(cfg, 0)


def test_run_id_ignores_field_order():
    """字典顺序不该影响 id —— 否则从 YAML 读进来的键序会让幂等失效。"""
    a = {"model": {"n_layer": 4, "n_head": 4}, "train": {"steps": 10}}
    b = {"train": {"steps": 10}, "model": {"n_head": 4, "n_layer": 4}}
    assert make_run_id(a, 0) == make_run_id(b, 0)


def test_run_id_ignores_cost():
    """**核心回归**：纯预算字段不得参与身份认定。

    cost 只影响报告里那一列钱，不影响训练出的权重。让它进哈希，
    就会「改价格 = 重跑整个矩阵」。
    """
    base = _cfg()
    cheap = deep_merge(base, {"cost": {"price_per_gpu_hour": 5.59,
                                       "assumed_tflops": 75.2}})
    pricey = deep_merge(base, {"cost": {"price_per_gpu_hour": 8.0,
                                        "assumed_tflops": 30.0}})
    assert make_run_id(cheap, 0) == make_run_id(pricey, 0), (
        "改了单价却换了 run_id —— 已完成的 run 会被当成没跑过而重跑"
    )


def test_run_id_changes_with_seed():
    cfg = _cfg()
    ids = {make_run_id(cfg, s) for s in (0, 1, 2)}
    assert len(ids) == 3


def test_run_id_changes_with_the_experiment():
    """真正影响训练结果的字段必须改变 id —— 否则会拿旧结果冒充新实验。"""
    base = _cfg()
    variants = {
        "tokenizer": deep_merge(base, {"data": {"tokenizer": "byte"}}),
        "steps": deep_merge(base, {"train": {"steps": 999}}),
        "n_layer": deep_merge(base, {"model": {"n_layer": 12}}),
        "seq_len": deep_merge(base, {"data": {"seq_len": 1024}}),
        "corpus": deep_merge(base, {"data": {"corpus": "corpus/other"}}),
        "vocab_pad": deep_merge(base, {"data": {"vocab_pad": 32000}}),
        "lr": deep_merge(base, {"train": {"lr": 1e-4}}),
    }
    ids = {name: make_run_id(cfg, 0) for name, cfg in variants.items()}
    ids["base"] = make_run_id(base, 0)
    assert len(set(ids.values())) == len(ids), (
        f"影响实验的字段没有改变 run_id：{ids}"
    )


def test_run_id_length_and_charset():
    rid = make_run_id(_cfg(), 0)
    assert len(rid) == 16
    assert all(c in "0123456789abcdef" for c in rid), rid


# ---------------------------------------------------------------------------
# 语料**内容**版本：run_id 只看路径，所以路径相同、内容换了也认不出来
# ---------------------------------------------------------------------------
def test_corpus_version_is_read_from_the_manifest(tmp_path):
    import json

    from research.runner import corpus_version_of

    c = tmp_path / "corpus" / "x"
    c.mkdir(parents=True)
    (c / "manifest.json").write_text(
        json.dumps({"corpus_version": "deadbeefcafe"}), encoding="utf-8")
    assert corpus_version_of(c) == "deadbeefcafe"


def test_corpus_version_is_empty_without_a_manifest(tmp_path):
    """没有 manifest（散文本语料、冒烟小文件）时给空串，不抛异常。"""
    from research.runner import corpus_version_of

    assert corpus_version_of(tmp_path / "nope") == ""
    d = tmp_path / "plain"
    d.mkdir()
    assert corpus_version_of(d) == ""


def test_corpus_version_is_empty_on_a_broken_manifest(tmp_path):
    """manifest 坏掉时也不能抛 —— 续跑路径必须容错，不能因为读不动就崩。"""
    from research.runner import corpus_version_of

    c = tmp_path / "bad"
    c.mkdir()
    (c / "manifest.json").write_text("{ 这不是 json", encoding="utf-8")
    assert corpus_version_of(c) == ""


def test_rebuilt_corpus_at_the_same_path_is_not_treated_as_done(tmp_path):
    """**核心回归**：同一路径重建语料 → run_id 不变 → 但不能再算「做过」。

    实测发生过一次：md-mix 因为配额配错被重建（内容从「7 大 1 小」变成
    8 域各 12.5%），而两次的 `data.corpus` 都是字符串 ``corpus/md-mix``。
    `run_id` 不含内容哈希，所以**新旧完全同 id**。只按 id 判重的后果是：
    sweep 一路跳过，报告「已完成 18/18」，磁盘上留的却是旧语料的结果。

    这次没炸只是因为旧语料恰好没跑出任何 run —— 纯属运气。
    """
    import json

    from research.sweep import already_done

    # 造一个带 manifest 的语料，让 corpus_version_of 能读出真实版本
    c = tmp_path / "md-mix"
    c.mkdir()
    (c / "manifest.json").write_text(
        json.dumps({"corpus_version": "newversion"}), encoding="utf-8")

    cfg = deep_merge(_cfg(), {"data": {"corpus": str(c)}})
    rid = make_run_id(cfg, 0)

    # 路径没变、内容换了 → 必须重跑
    assert already_done({rid: "oldversion"}, rid, cfg) is False
    # 内容一致 → 跳过
    assert already_done({rid: "newversion"}, rid, cfg) is True
    # 没记录过 → 当然要跑
    assert already_done({}, rid, cfg) is False


def test_legacy_rows_without_corpus_version_are_still_honoured():
    """旧结果没有 ``corpus_version`` 字段 → 按「做过」处理，**不许重跑历史实验**。

    加字段的那一天若把历史结果全判成没做过，就会重跑 54 个 run。
    本项目已经因为「一个不影响实验的字段参与身份认定」重跑过一次整个矩阵
    （改单价导致 run_id 全变），所以这条专门钉住。
    """
    from research.sweep import already_done

    cfg = _cfg()
    rid = make_run_id(cfg, 0)
    assert already_done({rid: ""}, rid, cfg) is True


def test_existing_ids_carries_the_corpus_version(tmp_path):
    from research.jsonl import append_jsonl
    from research.sweep import existing_ids

    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"run_id": "aaa", "corpus_version": "v1"})
    append_jsonl(p, {"run_id": "bbb"})          # 旧格式，没这个字段
    got = existing_ids(p)
    assert got["aaa"] == "v1"
    assert got["bbb"] == "", "缺字段应读成空串（= 无从判断），而不是 KeyError"

