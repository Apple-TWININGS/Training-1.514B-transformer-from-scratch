"""评分卡生产链的正确性：评分卡组装器、CPU 标准套件跑分、重叠检查。

为什么单独测
------------
这三块产出的是**报告里直接引用的数字**，而它们的失效方式都特别安静：

* 评分卡：某一行的 ``source`` 字段路径写错 ⇒ 那一格变成 ``None`` 显示「缺」，
  评审看到的是一个空格，不是一条错误；
* 标准套件：``A/B/C/D`` 若不是单 token，「一次题面前向读四个字母」的快速路径就**不成立**，
  但它仍会返回四个数（读同一个位置），看起来完全正常 —— 所以有一条测试把
  快速路径与仓库原判据 ``_seq_logp`` 逐位对齐；
* 重叠检查：题面只取题干、漏掉选项 ⇒ 漏检一半，而输出里没有任何迹象。

本文件**不加载任何 checkpoint**（那是分钟级），全部用合成数据 + 纯函数。
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research import bench_contamination as bc  # noqa: E402
from research import scorecard as sc  # noqa: E402
from research import std_bench_cpu as sb  # noqa: E402


# ---- 评分卡：取数与归一化 ----
def test_dig_returns_none_instead_of_raising():
    """路径不存在时返回 None（报告显示「缺」），而不是抛异常中断整张卡。"""
    obj = {"new": {"base": {"val_bpb": 1.4}}}
    assert sc.dig(obj, "new.base.val_bpb") == 1.4
    assert sc.dig(obj, "new.base.nope") is None
    assert sc.dig(obj, "new.cpt.val_bpb") is None
    assert sc.dig({"a": [10, 20]}, "a.1") == 20


def _fake_pmc() -> dict:
    """四阶段 × 五轴的最小面板。``base`` 在每一轴上都不差。"""
    return {"new": {
        "base": {"val_bpb": 1.4, "mc_acc": 0.60, "cloze_exact_raw": 0.0,
                 "format_instruct": 0.50, "repeated_instruct": 0.10},
        "cpt": {"val_bpb": 1.6, "mc_acc": 0.50, "cloze_exact_raw": 0.0,
                "format_instruct": 0.40, "repeated_instruct": 0.30},
        "sft": {"val_bpb": 2.0, "mc_acc": 0.45, "cloze_exact_raw": 0.0,
                "format_instruct": 0.56, "repeated_instruct": 0.73},
        "dpo": {"val_bpb": 2.8, "mc_acc": 0.30, "cloze_exact_raw": 0.0,
                "format_instruct": 0.16, "repeated_instruct": 0.50},
    }}


def test_composite_flags_degenerate_axis():
    """四阶段取值全同的轴必须被标出来 —— 它 min–max 归一化后不携带任何信息。"""
    labels = [a[0] for a in sc.AXES]
    c = sc.composite(_fake_pmc(), dict(zip(labels, sc.DEFAULT_WEIGHTS)))
    assert "知识·生成" in c["degenerate_axes"]
    # 退化的那一轴对四个阶段给出同一个值（0.5），不改变排序
    for s in c["normalized"]:
        assert c["normalized"][s]["知识·生成"] == 0.5


def test_composite_direction_lower_bpb_is_better():
    """val_bpb 越小越好：全面占优的 base 必须排第一，且分数最高。"""
    labels = [a[0] for a in sc.AXES]
    c = sc.composite(_fake_pmc(), dict(zip(labels, sc.DEFAULT_WEIGHTS)))
    assert c["order"][0] == "base"
    assert c["scores"]["base"] == max(c["scores"].values())


def test_sensitivity_weights_are_a_distribution():
    """敏感性分析报的必须是概率分布：各赢家占比之和 = 1。"""
    s = sc.sensitivity(_fake_pmc(), n=400, seed=1)
    assert abs(sum(s["winner_share"].values()) - 1.0) < 1e-9
    assert s["n_distinct_orders"] >= 1
    for name, v in s["named_alternatives"].items():
        assert abs(sum(v["weights"]) - 1.0) < 1e-9, name


def test_char_sigma_uses_only_char_rows():
    """σ 只由 char 的三行算，混进别的变体会把噪声底算大。"""
    two = {"divergence_rows": [
        {"variant": "char", "endpoint": 1.4273},
        {"variant": "char", "endpoint": 1.3935},
        {"variant": "char", "endpoint": 1.3792},
        {"variant": "byte", "endpoint": 9.9},
    ]}
    sd = sc._char_sigma(two)
    assert sd["mean"] < 1.5
    assert abs(sd["spread"] - (1.4273 - 1.3792)) < 1e-9


# ---- 标准套件：题面与判据 ----
def _item(subject="physics", answer="A") -> dict:
    return {"suite": "ceval", "subject": subject, "qid": 7, "question": "题干是什么？",
            "options": {c: f"选项{c}" for c in sb.LETTERS}, "answer": answer}


def test_build_prompt_plain_has_no_instruction():
    """``plain`` 模板必须真的不加指令 —— 它是「指令会不会干扰」的唯一对照臂。"""
    plain = sb.build_prompt(_item(), [], template="plain")
    ceval = sb.build_prompt(_item(), [], template="ceval")
    assert "单项选择题" not in plain
    assert "单项选择题" in ceval
    for c in sb.LETTERS:
        assert f"{c}. 选项{c}" in plain


def test_build_prompt_includes_shots_with_answers():
    """few-shot 的示例必须带答案，否则那不是示例，只是更长的题目。"""
    shots = [_item(answer="B")]
    p = sb.build_prompt(_item(), shots, template="ceval")
    assert p.count("答案：") == 2
    assert "B\n\n" in p


def test_summarize_reports_baselines_and_floors():
    """每条基线都要在：随机、全押字母、押注集中度。少一条就读不出地板。"""
    per_item = [
        {"suite": "ceval", "subject": "s1", "qid": 0, "gold": "A", "chosen": "A"},
        {"suite": "ceval", "subject": "s1", "qid": 1, "gold": "B", "chosen": "A"},
        {"suite": "ceval", "subject": "s2", "qid": 0, "gold": "A", "chosen": "C"},
        {"suite": "ceval", "subject": "s2", "qid": 1, "gold": "D", "chosen": "B"},
    ]
    for r in per_item:
        order = [r["chosen"]] + [c for c in sb.LETTERS if c != r["chosen"]]
        r["order"] = order
    s = sb.summarize({"per_item": per_item, "n_truncated": 0, "n_reserved": 0,
                      "fast_path": True, "normalization_identity": True}, n_subjects=2)
    assert s["n"] == 4 and s["hits"] == 1
    assert abs(s["acc"] - 0.25) < 1e-12
    assert abs(s["chance"] - 0.25) < 1e-12
    assert set(s["always_letter_acc"]) == set(sb.LETTERS)
    assert abs(s["always_letter_acc"]["A"] - 0.5) < 1e-12
    assert abs(s["majority_letter_baseline"] - 0.5) < 1e-12
    assert s["chosen_hist"]["A"] == 2


def test_summarize_empty_is_safe():
    assert sb.summarize({"per_item": [], "n_truncated": 0, "n_reserved": 0}) == {"n": 0}


def test_churn_separates_net_from_flips():
    """本项目的核心教训：净差可以是 0，而实际换手很大 —— 两者必须分开报。"""
    def mk(pairs):
        return {"per_item": [
            {"subject": s, "qid": i, "gold": "A", "chosen": ch,
             "order": [ch] + [c for c in sb.LETTERS if c != ch]}
            for i, (s, ch) in enumerate(pairs)]}
    # a 全对；b 把一半改错、另一半原本错的改对 ⇒ 净差 0，但换手 2
    a = mk([("s", "A"), ("s", "A"), ("s", "B"), ("s", "B")])
    b = mk([("s", "A"), ("s", "C"), ("s", "A"), ("s", "B")])
    c = sb.churn(a, b)
    assert c["hits_a"] == 2 and c["hits_b"] == 2
    assert c["net_items"] == 0
    assert c["flips"] == 2 and abs(c["flip_rate"] - 0.5) < 1e-12
    assert c["lose_a_right_b_wrong"] == 1 and c["gain_a_wrong_b_right"] == 1


def test_churn_counts_missing_items_separately():
    """两臂题集不一致时必须报出来，而不是把缺的题当成答错。"""
    a = {"per_item": [{"subject": "s", "qid": i, "gold": "A", "chosen": "A",
                       "order": list(sb.LETTERS)} for i in range(3)]}
    b = {"per_item": [{"subject": "s", "qid": i, "gold": "A", "chosen": "A",
                       "order": list(sb.LETTERS)} for i in range(2)]}
    c = sb.churn(a, b)
    assert c["n_common"] == 2 and c["n_a_only"] == 1
    assert c["net_items"] == 0 and c["flips"] == 0


def test_normalization_is_identity_for_single_token_candidates():
    """候选长度为 1 时长度归一化是恒等 —— 报告里必须照实说没检验过归一化那一项。"""
    per_item = [{"suite": "ceval", "subject": "s", "qid": 0, "gold": "A", "chosen": "A",
                 "order": list(sb.LETTERS)}]
    s = sb.summarize({"per_item": per_item, "n_truncated": 0, "n_reserved": 0,
                      "fast_path": True, "normalization_identity": True})
    assert s["normalization_identity"] is True


# ---- 重叠检查 ----
def test_item_text_includes_options():
    """题面必须含四选项：只扫题干会漏掉一半的题面，而且没有任何迹象。"""
    t = bc.item_text(_item())
    assert "题干是什么？" in t
    for c in sb.LETTERS:
        assert f"{c}. 选项{c}" in t


def test_ngram_window_length_is_the_documented_twelve():
    """报告里写的「12 字符窗口」必须与代码里的常数一致，否则口径对不上。"""
    assert bc.NGRAM == 12


def test_contamination_picks_three_distinct_corpora():
    """回归：K-12 键名里同时含 ``train`` 与 ``val``，用子串匹配会把三条都指到它上，
    于是整行恒为 0 —— 那是一个「看起来像干净结论」的静默错误。"""
    def scan(n_hit, chars, windows):
        return {"n_items_with_overlap": n_hit, "chars_scanned": chars,
                "total_exact_windows": windows, "total_distinct_positions": windows,
                "max_run_chars": 12, "hit_items": [
                    {"suite": "ceval", "subject": "s", "qid": 0, "exact": windows,
                     "distinct": windows, "max_run_chars": 12}] * n_hit}
    cont = {"n_items": 595, "scans": {
        "k12-mix train+val（K-12 语料，全量）": scan(0, 9_286_894, 0),
        "wiki-330m train（预训练语料，前 30M 字**采样**）": scan(15, 30_000_180, 321),
        "wiki-330m val（**对照基线**：评测集，不是训练集）": scan(1, 7_051_325, 4),
    }}
    cd = sc.contamination_density(cont)
    assert cd["keys"]["k12"].startswith("k12")
    assert cd["keys"]["train"].startswith("wiki-330m train")
    assert cd["keys"]["val"].startswith("wiki-330m val")
    assert cd["items_with_overlap"] == {"k12": 0, "train": 15, "val": 1}
    # 密度必须按语料长度归一，否则长语料天然多命中
    assert cd["density_per_mchar"][cd["keys"]["train"]] > 10.0
    assert 18.0 < cd["train_over_val"] < 20.0
    assert cd["top_hit_train"]["suite"] == "ceval"


def test_longest_run_distinguishes_copy_from_boilerplate():
    """12 字窗口命中 20 次可能是**20 处套话**，也可能是**一整段照抄** —— 只有连续段能区分。

    连续 k 个偏移（逐个 +1）⇒ 覆盖 ``k + 12 - 1`` 个字。
    """
    assert bc.longest_run([]) == 0
    # 20 处互不相邻的命中 ⇒ 最长只有 12 字
    assert bc.longest_run(list(range(0, 200, 10))) == 12
    # 20 个连续偏移 ⇒ 覆盖 20 + 12 - 1 = 31 字
    assert bc.longest_run(list(range(0, 20))) == 31
    # 重复偏移不能重复计数
    assert bc.longest_run([5, 5, 5]) == 12


def test_scan_corpus_counts_windows_and_distinct_positions_separately():
    """⚠️ 回归：``total_exact_windows`` 是**按块累加**的，同一条题面在多个块/文件里各命中
    一次就会被重复计数；``total_distinct_positions`` 才是干净的「不同题目位置数」。
    两者混淆会把「计数随语料变长而膨胀」读成「污染更严重」。
    """
    import tempfile  # noqa: PLC0415

    items = [{"suite": "ceval", "subject": "s", "qid": 0,
              "question": "甲" * 40, "options": {c: "乙" * 20 for c in sb.LETTERS},
              "answer": "A"}]
    body = "甲" * 40 + "\n" + "\n".join(f"{c}. {'乙' * 20}" for c in sb.LETTERS)
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        (d / "a.txt").write_text("前言" + body, encoding="utf-8")
        (d / "b.txt").write_text("别的" + body, encoding="utf-8")
        r = bc.scan_corpus("t", [d / "a.txt", d / "b.txt"], items)
    assert r["n_items_with_overlap"] == 1
    # 去重后的位置数 ≤ 窗口累加数（同一个题目位置被两个文件各命中一次只算一次）
    assert r["total_distinct_positions"] <= r["total_exact_windows"]
    assert r["max_run_chars"] >= 12


def _bench(acc: float, n: int, mode_share: float, rank: float,
           majority: float) -> dict:
    hits = int(round(acc * n))
    lo = max(0.0, acc - 0.05)
    hi = min(1.0, acc + 0.05)
    return {"arms": {"base|ceval|0shot": {
        "n": n, "hits": hits, "acc": acc, "chance": 0.25, "wilson95": [lo, hi],
        "mean_gold_rank": rank, "mrr": 0.5, "chosen_mode_share": mode_share,
        "majority_letter_baseline": majority, "n_subjects": 52}}}


def test_mcnemar_exact_known_values():
    """配对检验的已知值：b=42/c=60 双侧 p ≈ 0.092（不显著），b=1/c=30 显著。"""
    assert sc.mcnemar_exact(0, 0) == 1.0
    assert abs(sc.mcnemar_exact(42, 60) - 0.0920) < 0.005
    assert sc.mcnemar_exact(1, 30) < 1e-6
    # 对称：交换 b/c 不改变 p
    assert abs(sc.mcnemar_exact(42, 60) - sc.mcnemar_exact(60, 42)) < 1e-12


def test_discrimination_verdict_flags_floor_effect():
    """贴地板必须被判成「无分辨力」：CI 含随机值 + 二项不显著 + 名次不显著。"""
    d = sc.discrimination_verdict(_bench(0.2885, 260, 0.78, 2.450, 0.30),
                                  "base|ceval|0shot")
    assert d["ci_includes_chance"] is True
    assert d["p_binom_two_sided"] > 0.05
    assert d["p_rank"] > 0.05
    assert d["no_resolution"] is True


def test_discrimination_verdict_detects_a_real_effect():
    """真有分辨力时不能也报「无分辨力」—— 否则这条判决永远为真、等于没测。"""
    d = sc.discrimination_verdict(_bench(0.80, 260, 0.30, 1.20, 0.30),
                                  "base|ceval|0shot")
    assert d["ci_includes_chance"] is False
    assert d["p_binom_two_sided"] < 1e-6
    assert d["no_resolution"] is False


def test_rerun_noise_matches_runbook_6_5():
    """回归：同 seed 重跑噪声底跨 5.5× 是文档 §6.5 的结论，本卡从 raw 复算它。"""
    class L:
        COUNTS = (("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2))

        def get(self, key):
            if key not in ("pilot_s", "pilot_s2"):
                return None
            rows = []
            for i, (v, s) in enumerate(self.COUNTS):
                delta = 0.0 if key == "pilot_s" else (0.001 if v == "a" else 0.031)
                rows.append({"variant": v, "seed": s, "val_bpb": 1.0 + i * 1e-4 + delta})
            return rows
    rn = sc.rerun_noise(L())
    assert rn["available"] is True
    assert rn["n_pairs"] == 6
    assert abs(rn["per_variant_mean_abs"]["a"] - 0.001) < 1e-9
    assert abs(rn["per_variant_mean_abs"]["b"] - 0.031) < 1e-9
    assert abs(rn["ratio"] - 31.0) < 1e-6
    assert rn["matches_runbook_6_5"] is False


# ---- provenance：机器·精度列必须由产物**内容**派生，不是按文件名写死 ----


def _real(name: str) -> dict:
    """读一份**真的**存在于仓库里的产物（不是手搓的假数据）。"""
    return json.loads((sc.RESULTS / name).read_text(encoding="utf-8"))


def test_provenance_follows_the_content_not_the_file_name():
    """⭐ 正题：标签跟着**内容**走。内容改口说 bf16 时**不许**照旧写 fp32。"""
    got = sc.provenance_of("notes_probe_mc", {"device": "cuda:0", "amp": "off"},
                           sc.PROV_A800_FP32)
    assert "device=cuda:0" in got and "amp=off" in got and "fp32" in got
    try:
        sc.provenance_of("notes_probe_mc", {"device": "cuda:0", "amp": "bf16"},
                         sc.PROV_A800_FP32)
    except ValueError as e:
        assert "bf16" in str(e) and "off" in str(e), str(e)
        return
    raise AssertionError("产物自述 amp=bf16，标签却照旧通过 —— 守卫没在守")


def test_provenance_rejects_the_other_lines_artifact_under_the_right_name():
    """⭐ 用**真产物**复现：另一条线的 mc 拷成 ``notes-probe-mc.json`` 必须当场炸。

    ``sft-bulk-probe-mc.json`` 自述 ``amp=bf16``，而这一行登记的是 ``amp=off``。
    实测旧代码：换掉文件后 **5 行数字**从 0.4353 变成 0.4440，4 个「机器·精度」
    格子**一个都没变**；把 ``device``/``amp`` 原地改成 ``cpu``/``bf16`` 也一样，
    连一个数都不动 —— 标签与内容完全脱钩。
    """
    other = _real("sft-bulk-probe-mc.json")
    assert other["amp"] == "bf16", "前提变了：那份产物不再自述 bf16"
    try:
        sc.provenance_of("notes_probe_mc", other, sc.PROV_A800_FP32)
    except ValueError as e:
        assert "bf16" in str(e), str(e)
        return
    raise AssertionError("另一条线的产物被当成本行的产物放过了")


def test_provenance_rejects_a_wrong_device_too():
    """只换 device（精度仍是 off）也要炸 —— 否则这条守卫只是在认 amp 这一个字段。"""
    try:
        sc.provenance_of("notes_probe_mc", {"device": "cpu", "amp": "off"},
                         sc.PROV_A800_FP32)
    except ValueError as e:
        assert "cpu" in str(e), str(e)
        return
    raise AssertionError("device 被换掉了，守卫没炸")


def test_cpu_provenance_comes_from_the_std_bench_artifact():
    """标准套件的机器/torch/精度**全在产物里** ⇒ 整列都必须从内容读出来。"""
    d = _real("std-bench-cpu-ceval.json")
    got = sc.provenance_of("std_ceval", d, sc.PROV_CPU)
    assert d["provenance"]["machine"] in got
    assert f"torch {d['provenance']['torch']}" in got
    assert f"device={d['provenance']['device']}" in got
    d2 = json.loads(json.dumps(d))
    d2["provenance"]["device"] = "cuda:0"
    try:
        sc.provenance_of("std_ceval", d2, sc.PROV_CPU)
    except ValueError as e:
        assert "cuda:0" in str(e), str(e)
        return
    raise AssertionError("产物自述 cuda:0，本行仍按「本机 CPU」标 —— 守卫没在守")


def test_posttrain_mc_keeps_the_inferred_label_instead_of_a_made_up_value():
    """⚠️ ``posttrain-mc.json`` **不自述** amp/device ⇒ 只能标「推断」，不许编一个值。

    这是唯一**不该**改成「从内容读」的一行：内容里没有这些字段。改动方向是保留
    推断标注 + 加一条断言 —— 哪天它开始自述，那句话就不再成立、必须重写。
    """
    pmc = _real(sc.FILES["posttrain_mc"])
    assert sc.provenance_of("posttrain_mc", pmc, sc.PROV_A800_INFERRED) == sc.PROV_A800_INFERRED
    assert "推断" in sc.PROV_A800_INFERRED
    pmc2 = json.loads(json.dumps(pmc))
    pmc2["amp"] = "off"
    try:
        sc.provenance_of("posttrain_mc", pmc2, sc.PROV_A800_INFERRED)
    except ValueError as e:
        assert "自述" in str(e), str(e)
        return
    raise AssertionError("产物开始自述了，「推断」那句不再成立却没人说话")


def test_no_row_has_a_shifted_provenance_source_or_status():
    """⭐ 回归：``_row`` 多传一个位置参数会把 prov/source/status **整体串位**。

    实测旧代码有 2 行串位（``噪声底`` 与 ``污染``）：provenance 列装的是口径说明、
    source 列装的是机器·精度、status 列装着文件路径。数字全对，所以没人看得出来 ——
    而那两行的「机器·精度」列**实际上是空的**。``status`` 是**完整**的探针：多传的
    那个参数一定落在它上面，所以它不再等于 ``ok``/``pending``。
    """
    rows = sc.build_rows(sc.Loader(sc.RESULTS),
                         {"available": False, "reason": "本测试不读语料地板"})
    assert rows, "一行都没生成？"
    bad = [r["dimension"] for r in rows if r["status"] not in ("ok", "pending")]
    assert not bad, f"这些行的 status 被串位了（应只有 ok/pending）：{bad}"
    # 串位的第二种形状：provenance 列里装的是口径说明（实测以 ⚠️ 开头）。
    bad_prov = [r["dimension"] for r in rows if r["provenance"].startswith("⚠️")]
    assert not bad_prov, f"这些行的 provenance 列装的是口径说明，不是机器·精度：{bad_prov}"


# ---- L 档 BPB 基线：现读产物、读不到就抛、不许写死 ----
#: L 档种子加固后的两个臂。⚠️ 合起来才是 n=5；只读 `pilot-l` 是加固前的 3 seed。
L_ARMS = ("pilot-l", "pilot-l-s2")


def _l_bpb_sep_from_raw() -> int:
    """从 raw jsonl **现算** L 档（5 seed）末点口径的可分对数 —— 不读任何二手产物。"""
    from research.pilot_analysis import load_groups, pairwise_significance
    main: dict = {}
    for name in L_ARMS:
        for v, rows in load_groups(sc.RESULTS / f"{name}.jsonl").items():
            main.setdefault(v, []).extend(rows)
    return sum(1 for p in pairwise_significance(main) if p["significant"] is True)


def test_l_bpb_baseline_is_read_not_hardcoded():
    """⭐ 评分卡的 BPB 基线必须**现算**一致，不许在代码里写死。

    真实事故：``scorecard.py`` 里写死过 ``bpb_sep = 3``（n=3 的值），而 L 档已加固到
    5 seed —— 末点是 **0/15**。比一句散文过期更坏的是它**每跑一次就重新生产一份错的
    评分卡**，还据此推导「哪个模式更锐利」。所以：数字现读、读不到就抛、产物必须写新值。
    """
    raw = _l_bpb_sep_from_raw()
    got = sc.l_bpb_baseline(_real(sc.FILES["pilot_l_two_keys"]))
    assert got["val_bpb"]["n_sep_t3"] == raw, (
        f"产物说 BPB 末点可分 {got['val_bpb']['n_sep_t3']}/15，raw jsonl 现算 {raw}/15"
    )
    assert got["n_arm"] == 5, f"L 档每变体的 run 数应为 5，实得 {got['n_arm']}"
    md = (sc.RESULTS / "scorecard.md").read_text(encoding="utf-8")
    assert f"BPB 末点 {raw}/15" in md, "评分卡产物里没有现算的 BPB 基线"
    assert "BPB 末点 3/15" not in md, "产物里还留着旧的 3/15 当**当前**基线"


def test_l_bpb_baseline_refuses_a_missing_or_partial_artifact():
    """⚠️ 读不到就**抛**，不许退化成默认值 —— 一个好看的默认值会静默进结论。"""
    for bad in (None, {}, {"pairs_bonferroni": {}},
                {"pairs_bonferroni": {"val_bpb": {}}}):
        with pytest.raises(ValueError):
            sc.l_bpb_baseline(bad)


def test_generation_panel_baseline_uses_the_same_arm():
    """生成侧面板的「对照」句必须与评分卡读**同一份产物**，且不许写死旧值。

    这两处曾经各写一份「3/15、加窗口项 2/15、best 5/15」（n=3），下游还会逐字引用 ——
    于是同一个过期数在「产物」「引用的产物」里各存一份。
    """
    from research import generation_panel as gp
    b = gp.l_bpb_baseline()
    assert b["val_bpb"]["n_sep_t3"] == _l_bpb_sep_from_raw()
    assert b["n_arm"] == 5
    md = (sc.RESULTS / "pilot-l-generation.md").read_text(encoding="utf-8")
    assert f"BPB 末点 {b['val_bpb']['n_sep_t3']}/{b['val_bpb']['n_pairs']}" in md
    assert "BPB 末点 3/15" not in md, "生成侧产物里还留着旧的 3/15"
