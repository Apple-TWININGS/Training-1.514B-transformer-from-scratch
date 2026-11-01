"""报告生成器的守卫：**`--check` 必须真的能抓住手改**，**名字与内容两道都要守**。

为什么单独立一条：本项目的判据是「数字全部由代码生成」，而这条性质**没有任何自动
检查在守**。上一版的 `--check` 只核「索引里那几个值还在不在 markdown 里」——
**有人手改了正文却不动索引，它照样全绿**，正是本项目反复吃过的「守卫不守卫」。

第二组（`probe` 那几条）守的是**拿错文件**，不是手改：`FILES` 里 `probe_eval` 一度写成
`notes-probe-eval.json`，而 `research/results/` 下同名的那份是**笔记线的 5 档**产物。
实测把 5 档那份喂进本生成器：**退出码 0**，§4 的表变成 cpt_old/sft/dpo/cpt_new，
§8 的结论从「没有」翻成「有」——出一份错报告而**没有任何东西会说话**。所以现在的
判据是「staged 的档位集合必须恰好是 base/sft_bulk_A/sft_bulk_B，否则当场抛」。

⚠️ 这些测试**不用 pytest 的 fixture**（自己开临时目录）：这样在本机已经有别的
pytest 在跑、按纪律不能再起一个时，仍然能用「直接调用测试函数」的方式验完。
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

PROJECT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research import sft_bulk_report as RB  # noqa: E402

RESULTS = PROJECT / "research" / "results"
REPORT_MD = PROJECT / "docs" / "reports" / "研究报告-SFT批量数据.md"

#: 生成已提交报告时用的 staged 名 → `research/results/` 里的实际文件名。
#: `probe_mc` 这一条是**补上的**：补它之前 §4 的 McNemar/Bonferroni 表**静默缺席**
#: ——渲染时 `if mc:` 没进，而当时 staged 目录里确实没有那份 mc，没有任何东西会说话。
#: 现在它是硬输入：少一个文件 `_stage` 直接抛，报告也就重生成不出来。
STAGED_SOURCES = {
    "sft-bulk-audit.json": "sft-bulk-audit.json",
    "sft-bulk-audit-wiki.json": "sft-bulk-audit-wiki.json",
    "panel.json": "sft-lr15-panel.json",
    # 上一批（bulk）的面板：做**跨批可复现性对照**用，不出结论。
    "sft-bulk-panel.json": "sft-bulk-panel.json",
    "sft-bulk-probe-eval.json": "sft-lr15-probe-eval.json",
    "sft-bulk-probe-mc.json": "sft-lr15-probe-mc.json",
    "1-sft-A.report.json": "sft-lr15-A15.report.json",
    "2-sft-B.report.json": "sft-lr15-cont.report.json",
    "vram-probe.json": "sft-bulk-vram-probe.json",
    "corpus-drift.json": "sft-bulk-corpus-drift.json",
    # 「会说话」那一批：四档解码 × 三档尺子的成句率 + 逐条原始输出。
    # 它是 `talk_eval` 的唯一原始证据，缺了 §7 整节会写成「缺产物」。
    "talk.json": "sft-lr15-talk.json",
    # 同一份 `talk.json` 的**未播种**旧版（原样留档）。§7b.2 拿它做播种前后并排，
    # 并给那个报错的 `1.0000` 留痕；删了它，撤回就没有实物可对。
    "sft-lr15-talk-unseeded.json": "sft-lr15-talk-unseeded.json",
    # EOS 臂：成句率验收 + 两个 BPB 口径 + 播种离散度实测（本节主读数的唯一来源）。
    "sft-eos-talk.json": "sft-eos-talk.json",
    "sft-eos-bpb.json": "sft-eos-bpb.json",
    "sft-eos-seed-spread.json": "sft-eos-seed-spread.json",
    "sft-eos-seed-spread-lr15.json": "sft-eos-seed-spread-lr15.json",
    # 任务 B（只改解码规则）、任务 A（A15+EOS）、任务 C（组合）与 A 的 BPB 对照。
    "sft-eos-tb-b0.json": "sft-eos-tb-b0.json",
    "sft-eos-tb-b1.json": "sft-eos-tb-b1.json",
    "sft-eos-tb-b2.json": "sft-eos-tb-b2.json",
    "sft-eos-ta-c0.json": "sft-eos-ta-c0.json",
    "sft-eos-tc-c1.json": "sft-eos-tc-c1.json",
    "sft-eos-bpb-a15.json": "sft-eos-bpb-a15.json",
    # 语域续写那批的成品自查（3,202 条的出处）—— §7d 的「数据多几倍」由它算出来。
    "sft-cont-data-report.json": "sft-cont-data-report.json",
    # 五臂合并表（唯一变量 = 停止规则）：由 research/sft_eos_merge.py 从上面几份产物生成。
    # §7e 靠它给出「题面同一性」的机械证据 —— 没有它，跨产物的并列只是「看起来并列」。
    "sft-eos-merged.json": "sft-eos-merged.json",
}


def _fake_artifacts(n_a: int = 27406) -> dict:
    """一份最小的产物集合：够渲染第 1 节与第 3 节，其余节显式写「缺产物」。"""
    audit = {
        "n_sft": n_a,
        "families": {"notes": {"raw": 5329, "after_pair_dedup": 5322,
                               "after_near_dedup": 5237, "after_answer_cap": 4954,
                               "cap": 0},
                     "classics": {"raw": 16937, "after_pair_dedup": 16830,
                                  "after_near_dedup": 16718, "after_answer_cap": 16664,
                                  "cap": 18000}},
        "kinds": {"cloze_para": 19271},
        "qa_template_share": 0.0975,
        "avg_prompt_chars": 158.9,
        "avg_answer_chars": 12.5,
        "dropped_samples": 46,
        "audit_probe": {"overlap": 0, "pair_hash_overlap": 0, "prompt_exact_overlap": 0,
                        "n_refs": 611},
        "audit_cloze_val": {"overlap": 0, "pair_hash_overlap": 0, "prompt_exact_overlap": 0,
                            "n_refs": 100},
        "selfcheck": {"sourced": n_a, "n": n_a, "blank_position_ok": 24676,
                      "blank_position_checked": 24676, "minhash_near_dup_groups": 0},
        "samples_20": [{"mechanically_ok": True}] * 20,
    }
    train = {"steps": 17128, "n_pairs": n_a, "final_loss": 2.5, "wall_s": 1800,
             "init": "checkpoints/runs/e1e04d0216beee28.pt"}
    return {"audit_a": audit, "audit_b": None, "panel": None, "probe_eval": None,
            "probe_mc": None, "train_a": train, "train_b": None, "vram": None,
            "drift": None, "talk": None, "panel_bulk": None, "prior_probe": None,
            "talk_unseeded": None, "eos_talk": None, "eos_bpb": None,
            "eos_spread": None, "eos_spread_lr15": None,
            "tb_b0": None, "tb_b1": None, "tb_b2": None,
            "ta_c0": None, "tc_c1": None, "bpb_a15": None,
            "cont_data": None, "eos_merged": None}


def _write(art: dict, path: pathlib.Path) -> None:
    path.write_text(RB.build(art, 16).md(), encoding="utf-8", newline="\n")


def _check(art: dict, path: pathlib.Path) -> None:
    """复刻 ``cmd_build --check`` 的判据（逐字节重生成比对）。"""
    want = RB.build(art, 16).md()
    got = path.read_text(encoding="utf-8")
    assert want == got, "markdown 与由 JSON 重生成的版本不一致"


def test_check_passes_on_a_freshly_generated_report():
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "r.md"
        art = _fake_artifacts()
        _write(art, p)
        _check(art, p)


def test_check_catches_a_hand_edited_number():
    """**这条是重点**：改正文、不动索引，旧版 --check 会放过它。"""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "r.md"
        art = _fake_artifacts()
        _write(art, p)
        text = p.read_text(encoding="utf-8")
        assert "27,406" in text
        p.write_text(text.replace("27,406", "27,407", 1), encoding="utf-8")
        try:
            _check(art, p)
        except AssertionError:
            return
        raise AssertionError("手改正文之后 --check 仍然通过 —— 守卫没在守")


def test_numbers_are_read_from_the_json_not_hardcoded():
    """把 JSON 里的条数换掉，markdown 必须跟着换（否则数字是写死在代码里的）。"""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "r.md"
        _write(_fake_artifacts(27406), p)
        a = p.read_text(encoding="utf-8")
        _write(_fake_artifacts(31000), p)
        b = p.read_text(encoding="utf-8")
        assert "27,406" in a and "27,406" not in b
        assert "31,000" in b


def test_epoch_is_computed_from_steps_batch_and_pairs():
    """epoch = 步数 × batch ÷ 条数；5,709 × 48 ÷ 27,406 = 9.999（恰好卡在上限内）。"""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "r.md"
        _write(_fake_artifacts(27406), p)
        t = p.read_text(encoding="utf-8")
        assert "9.9996" in t, "epoch 没按 步数×batch÷条数 算出来"


def test_missing_artifacts_are_declared_not_silently_skipped():
    """缺产物时必须**显式写缺**：安静地少一节，读的人会以为那件事没发生。"""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "r.md"
        _write(_fake_artifacts(), p)
        t = p.read_text(encoding="utf-8")
        assert t.count("（缺产物") >= 3, t.count("（缺产物")


def test_number_index_lists_every_claim():
    """索引里的条数必须等于登记的数字个数 —— 否则有数字没被守卫覆盖。"""
    rep = RB.build(_fake_artifacts(), 16)
    md = rep.md()
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and ln.count("|") == 4]
    listed = [ln for ln in rows if ln.split("|")[1].strip() not in
              ("名称", "---", "")]
    assert len(listed) == len(rep.claims), (len(listed), len(rep.claims))


# ───────────────────────── 内容守卫：拿到错文件要当场炸 ─────────────────────────


def _real(name: str) -> dict:
    """读一份**真的**存在于仓库里的产物（不是手搓的假数据）。"""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _stage(d: pathlib.Path) -> pathlib.Path:
    """按 `RB.FILES` 约定的名字，把已提交的产物摆进 ``d``（生成已提交报告的那套）。"""
    for staged, real in STAGED_SOURCES.items():
        (d / staged).write_bytes((RESULTS / real).read_bytes())
    return d


def test_staged_probe_names_do_not_reuse_another_lines_file_names():
    """⭐ 命名回归：probe 那两份**不许**叫 `notes-probe-*.json`。

    那两个名字在 `research/results/` 里属于**笔记线**（5 档），同名而内容不同 —— 实测
    按名字直接拷会静默生出一份错报告，所以这条钉住名字本身。
    """
    assert RB.FILES["probe_eval"] == "sft-bulk-probe-eval.json"
    assert RB.FILES["probe_mc"] == "sft-bulk-probe-mc.json"
    assert not [v for v in RB.FILES.values() if v.startswith("notes-")]


def test_probe_guard_rejects_the_five_tier_notes_file():
    """⭐ 拿真文件喂：5 档的笔记线评测必须被拒，且异常里要写出**实际读到的档位名**。"""
    ev = _real("notes-probe-eval.json")
    assert len(ev["stages"]) == 5, "前提变了：这份文件不再是 5 档"
    try:
        RB.check_probe_stages(ev, "notes-probe-eval.json")
    except ValueError as e:
        msg = str(e)
        assert "cpt_old" in msg and "cpt_new" in msg, f"异常里没写实际档位名：{msg}"
        assert "5 档" in msg, f"异常里没写实际档数：{msg}"
        return
    raise AssertionError("5 档的笔记线文件被放过了 —— 守卫没在守")


def test_probe_guard_accepts_the_four_tier_lr15_file():
    """反向自测：正常文件必须**不抛**（一条永远红的守卫与一条永远绿的一样没用）。

    ⚠️ 2026-10-07 由三档断言改成四档断言 —— **是「换一个特定的期望集合」，
    不是「放宽成包含」**：判据仍是「必须恰好相等」。
    """
    ev = _real("sft-lr15-probe-eval.json")
    assert set(ev["stages"]) == RB.EXPECTED_PROBE_STAGES
    RB.check_probe_stages(ev, "sft-lr15-probe-eval.json")      # 不抛 = 通过


def test_probe_guard_catches_a_single_renamed_stage():
    """只差**一个**档位名也要炸 —— 否则这条守卫只是在认「3 档 vs 5 档」。"""
    ev = _real("sft-lr15-probe-eval.json")
    ev["stages"]["sft_bulk_C"] = ev["stages"].pop("sft_bulk_A")
    try:
        RB.check_probe_stages(ev, "手改过的产物")
    except ValueError as e:
        assert "sft_bulk_C" in str(e), str(e)
        return
    raise AssertionError("只改了一个档位名，守卫没炸")


def test_load_all_fires_the_guard_when_wrong_content_sits_at_the_right_name():
    """⭐ 本任务的正题：文件名**完全正确**、内容是别条线的，也必须炸。

    这正是「靠改名约定」堵不住的口子：谁把笔记线那份拷成 `sft-bulk-probe-eval.json`，
    以前没有任何东西会说话，报告照出、退出码 0。
    """
    with tempfile.TemporaryDirectory() as d:
        dd = _stage(pathlib.Path(d))
        (dd / RB.FILES["probe_eval"]).write_bytes(
            (RESULTS / "notes-probe-eval.json").read_bytes())
        try:
            RB.load_all(dd)
        except ValueError as e:
            assert "cpt_old" in str(e), str(e)
            return
        raise AssertionError("错文件躺在正确文件名下被静默读入了 —— 守卫没在守")


def test_build_also_fires_the_guard_for_hand_assembled_artifacts():
    """第二个入口也要守：`build()` 的 `art` 可能是别人手工攒的 dict（换入口的缝）。"""
    art = _fake_artifacts()
    art["probe_eval"] = _real("notes-probe-eval.json")
    try:
        RB.build(art, 16)
    except ValueError as e:
        assert "cpt_old" in str(e), str(e)
        return
    raise AssertionError("手工攒的 art 绕过了守卫")


def test_committed_report_is_reproducible_from_the_committed_artifacts():
    """⭐ 已提交的报告必须能由产物逐字节重生成 —— 名字改错会在这里变红。

    它同时钉住三件事：`FILES` 里的名字都真的存在（否则该节写成「缺产物」、md 变了）、
    读到的内容确实是本批那三档（错文件会被 `check_probe_stages` 当场拦住）、
    以及 `STAGED_SOURCES` 覆盖了 `FILES` 的全部条目（少一条就少一节产物）。
    """
    assert set(STAGED_SOURCES) == set(RB.FILES.values()), \
        "产物名单变了：STAGED_SOURCES 要跟着改（多了/少了文件名）"
    with tempfile.TemporaryDirectory() as d:
        art = RB.load_all(_stage(pathlib.Path(d)))
        got = RB.build(art, 16).md()
    assert got == REPORT_MD.read_text(encoding="utf-8"), \
        "已提交的报告与由产物重生成的版本不一致（改完生成器要重跑一次再提交）"


# ───────────────────── §4 的 McNemar/Bonferroni 表：不许再静默缺席 ─────────────────────


def _staged_art() -> dict:
    """一份真的 staged 产物集合（临时目录用完即删，所以每次现建）。"""
    with tempfile.TemporaryDirectory() as d:
        return RB.load_all(_stage(pathlib.Path(d)))


def test_committed_report_carries_the_mcnemar_table_from_the_mc_artifact():
    """⭐ 已提交报告 §4 必须有 McNemar/Bonferroni 表，且每一格都由 mc 产物算出。

    这一节曾经**静默缺席**：报告推上去了、`--check` 全绿、没有任何东西说话 ——
    渲染时 `if mc:` 没进，而当时 staged 目录里确实没有那份 mc 产物。
    """
    mc = _real("sft-lr15-probe-mc.json")
    assert set(mc["stages"]) == RB.EXPECTED_PROBE_STAGES, set(mc["stages"])
    pairs = mc["significance"]["all"]["pairs"]
    # ⚠️ 2026-10-07 由 3 对改成 6 对：探针档位由三档（base/臂A/臂B）改成四档
    # （base/臂A/A15/cont）⇒ C(4,2) = 6 对。**这是有意识地改前提，不是放宽断言。**
    assert len(pairs) == 6, f"前提变了：mc 产物不再是 6 对，而是 {len(pairs)}"
    text = REPORT_MD.read_text(encoding="utf-8")
    for k, v in pairs.items():
        row = f"| {k} | {v['delta']:+.4f} | {round(v['p'], 4):.4f} |"
        assert row in text, f"§4 里没有这一行（或数字对不上）：{row}"
    assert f"Bonferroni 阈值 = 0.05 / {len(pairs)}" in text


def test_mcnemar_table_disappears_when_the_mc_artifact_is_missing():
    """反向自证：拿掉 mc 产物，那一节必须消失 —— 否则上一条测的是别的什么。

    这正是那次静默缺节的机制，所以「表在不在」确实取决于那份产物，而不是巧合。
    """
    with tempfile.TemporaryDirectory() as d:
        dd = _stage(pathlib.Path(d))
        (dd / RB.FILES["probe_mc"]).unlink()
        md = RB.build(RB.load_all(dd), 16).md()
    assert "对比（全量 232 题）" not in md
    assert "对比（全量 232 题）" in REPORT_MD.read_text(encoding="utf-8")


def test_the_per_item_resolution_is_a_claim_not_a_prose_literal():
    """⚠️ 「232 题时 1 道题 = 0.0043」原先**写死在散文里**，且从没被审计闸看见过。

    那一行只在 mc 产物存在时才渲染，而那份产物一直缺着 ⇒ 补上产物时审计当场变红
    （`0.0043` 既不是 claim、也不在任一产物原文里）。现在它由 `n_items` 算出来。
    """
    art = _staged_art()
    rep = RB.build(art, 16)
    hit = [c for c in rep.claims if c[0] == "每道题的分辨力（§4）"]
    assert hit, "每道题的分辨力没登记成 claim —— 又被写回散文数字了"
    _name, value, src = hit[0]
    assert src == RB.FILES["probe_eval"], src
    assert value == f"{1.0 / art['probe_eval']['n_items']:.4f}"
    assert f"题时 **1 道题 = {value}**" in REPORT_MD.read_text(encoding="utf-8")

def _talk_artifacts():
    """最小 talk 夹具：够渲染第 7 节（三个指标同进同出）。"""
    def cell(fam, mode, n, any_cal, bare, rows):
        return {"family": fam, "mode": mode, "n": n,
                "sentence_rate_cal": any_cal, "bare_sentence_rate_cal": bare,
                "sentence_rate_v1": any_cal, "sentence_rate_v3": any_cal}
    return {
        "stages": {"toy": {
            "summary": {"续写|t0.8_block4": cell("续写（留出笔记）", "t0.8_block4", 12, 1.0, 0.083, 12)},
            "rows": [{"family": "续写（留出笔记）", "mode": "t0.8_block4",
                      "generated": "这是一句完整的话，用来测试。"} for _ in range(12)]}},
        "calibration": {"control": {"passed": 410, "n": 500, "pass_rate": 0.82,
                                    "calibration_only_passed": 410,
                                    "calibration_only_n": 434,
                                    "calibration_only_rate": 0.9447, "target": 0.95}},
    }


def test_talk_readings_are_claims_and_the_guard_can_fail():
    """接入 talk_eval 之后：① any_cal / bare_cal / 循环条数 **三个都进 claim**；
    ② 有人改动其中任何一个数，``--check`` 必须**真的红**（接上是「跑过了」，能红才是「接上了」）。"""
    art = _fake_artifacts()
    art["talk"] = _talk_artifacts()
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "r.md"
        text = RB.build(art, 16).md()
        for name, _v, _s in RB.build(art, 16).claims:
            pass
        names = [n for n, _v, _s in RB.build(art, 16).claims]
        for need in ("any_cal", "bare_cal", "循环条数"):
            assert any(need in n for n in names), f"{need} 没进 claim 索引"
        path.write_text(text, encoding="utf-8", newline="\n")
        _check(art, path)
        path.write_text(text.replace("`1.0000`", "`0.9000`", 1), encoding="utf-8")
        try:
            _check(art, path)
        except AssertionError:
            return
        raise AssertionError("改了 talk 读数之后 --check 仍然通过 —— 守卫没在守")
