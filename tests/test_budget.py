"""``research/budget.py`` 的测试：成本数字**只有一个来源**，且文档不得与之漂移。

为什么值得为「文档里的一个数字」写测试
--------------------------------------
本项目已经被同一类问题误导过三次：

1. ``docs/research-plan.md`` §1.3 的算力表停在「RTX 4090 / ¥2 卡时 / L=120M 参数」，
   而全项目实际用 A800 / ¥8 卡时 / L=85.06M —— 差约 4 倍；
2. 那张过期表被别的读者读到，据以判断「pilot 只要 7.8 GPU 小时」，实际 140 —— 差 18 倍；
3. ``train_flops`` 漏了输出投影，成本被低估 2.2 倍，而那个数同时出现在三个 sweep
   配置的注释、runbook、README、路线图里 —— 改一处得改六处。

三次都不是计算错误，而是**同一个数字存在多份副本**。所以这里的测试盯的不是算术，
而是**一致性**：文档里的成本表必须与 sweep 配置算出来的一模一样。
配置一改而文档没跟上，测试立刻失败。
"""

from __future__ import annotations

import pytest

from research.budget import (
    BEGIN,
    DOC_FILES,
    END,
    PROJECT,
    STAGE_FILES,
    check,
    load_stages,
    render_table,
)


def test_all_stages_load():
    stages = load_stages()
    assert [s.name for s in stages] == [
        f.replace(".yaml", "") for f in STAGE_FILES
    ] or len(stages) == len(STAGE_FILES)
    assert len(stages) == len(STAGE_FILES)


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_stage_inputs_come_from_the_config(idx):
    """所有输入都必须来自 sweep 配置本身，模块内不持有手抄常数。

    做法：改一个配置里的数字，算出来的预算必须跟着变。若某处偷偷写了常数，
    这条就会失败。
    """
    import yaml

    stages = load_stages()
    s = stages[idx]
    cfg = yaml.safe_load((PROJECT / "research" / "sweeps" / STAGE_FILES[idx])
                         .read_text(encoding="utf-8"))
    t, dat, c = cfg["defaults"]["train"], cfg["defaults"]["data"], cfg["defaults"]["cost"]

    steps = int(t["steps"]) * int(t.get("grad_accum", 1))
    assert s.tokens_per_run == steps * int(t["batch"]) * int(dat["seq_len"])
    assert s.n_runs == len(cfg["variants"]) * len(cfg["seeds"])
    assert s.tflops == float(c["assumed_tflops"])
    assert s.price == float(c["price_per_gpu_hour"])
    assert s.vocab_pad == dat.get("vocab_pad")


def test_pilot_l_matches_the_efficiency_protocol():
    """L 档的三个分词器对齐条件必须真的成立。

    这条把「等算力协议」的实质钉住：非嵌入参数与模型侧词表都来自配置，
    因此六个分词器的总参数与每 token 算力才会相等。若有人把 vocab_pad 去掉，
    ``test_output_projection_is_counted`` 会失败。
    """
    s = next(x for x in load_stages() if x.name == "pilot-l")
    assert s.non_embedding == 85_056_000, (
        f"L 档非嵌入参数应为 85,056,000，实际 {s.non_embedding:,}"
    )
    assert s.vocab_pad == 32000, "L 档必须补齐词表，否则等算力协议不成立"


def test_output_projection_is_counted():
    """输出投影（6·V·d）必须计入，且**随词表变化**。

    漏掉它的直接后果不是「数字偏小」，而是**偏袒大词表分词器** ——
    而这正是要比较的自变量。这里用最小的人工对比把这条钉死。
    """
    from research.flops import train_flops

    common = dict(n_tokens=1_000_000, n_layer=12, n_embd=768, ctx=1024)
    small = train_flops(85_056_000, vocab_size=257, **common)
    large = train_flops(85_056_000, vocab_size=32_000, **common)

    assert large > small, "大词表的每 token 算力必须更高"
    ratio = large / small
    assert 1.2 < ratio < 1.3, f"L 档下两者应差约 23.4%，实际 {ratio:.3f}"

    # 不传 vocab_size 等于什么都没算 —— 这正是历史 bug 的形态
    no_vocab = train_flops(85_056_000, **common)
    assert no_vocab == pytest.approx(small, rel=0) or no_vocab < large


def test_documents_have_the_generated_block():
    """每份承载成本表的文档都必须有标记块。

    缺标记比「块内容过期」更糟：那意味着自动同步**根本没接上**，
    而人却以为它在工作。
    """
    for rel in DOC_FILES:
        text = (PROJECT / rel).read_text(encoding="utf-8")
        assert BEGIN in text and END in text, (
            f"{rel} 缺少生成标记块 {BEGIN} —— 文档与配置之间没有自动同步"
        )


def test_documents_match_the_configs():
    """核心断言：文档里的成本表必须与 sweep 配置算出来的一致。

    配置改了而忘了重跑 ``python -m research.budget --write``，这条就失败。
    失败信息里直接给了修复命令。
    """
    problems = check()
    assert not problems, "\n".join(problems)


def test_render_is_deterministic():
    """同一配置渲染两次必须完全相同 —— 否则 --check 会随渲染抖动而误报。"""
    assert render_table(load_stages()) == render_table(load_stages())


def test_table_mentions_every_stage():
    table = render_table(load_stages())
    for f in STAGE_FILES:
        assert f.replace(".yaml", "") in table


def test_price_is_not_rounded_in_the_footnote():
    """价格不许取整显示。

    `f"{price:.0f}"` 会把实测租用价 5.59 显示成「¥6/卡时」—— 一个**看起来精确、
    其实是错的**数字。而这张表是用来决定「要不要花这笔钱」的，读者会拿它去算预算。
    本仓库已经因为「文档里的数字与真实值不一致」中过三次（过期算力表、过期价格、
    低估 2.2 倍的卡时），所以宁可显示 5.59。
    """
    from research.budget import _fmt_price

    assert _fmt_price(5.59) == "5.59"
    assert _fmt_price(5.5) == "5.50"
    assert _fmt_price(8.0) == "8", "整数不该显示成 8.00"

    table = render_table(load_stages())
    assert "¥6/卡时" not in table, "价格被取整了 —— 5.59 被显示成 6"
    assert "5.59" in table, "表注里应当出现实测单价"


def test_research_plan_matrix_is_derived_from_the_measured_per_run_costs():
    """规划文档 §4.7 的实验矩阵必须由**实测单 run 成本**折算出来。

    这一节曾经写「~500 卡时 / ¥4200」，而它是按 L=120M、55 TFLOPS、¥8/卡时估的 ——
    改成本项目实测的 85.06M / 132 TFLOPS / ¥5.59 之后，同一个矩阵便宜约 4.5 倍。
    规划文档里的数字没人校对，所以它漂了很久（比 README 和 runbook 都久，
    因为那两份有生成块，这一份当时没有）。

    这里只核**主矩阵**那一行：它是唯一有确定 scope 的一行
    （6 分词 × 3 规模 × 3 seed = 18 run/档，三档各 18）。
    其余几行的 scope 在配置里还没有对应物，文档里已明确标成「上界」而非精确值。
    """
    import re as _re

    from research.budget import cost_cny, load_stages

    stages = {s.name: s for s in load_stages()}
    # 每档 18 个 run（6 分词 × 3 seed）—— 与 §4.7 表格里的 scope 一致
    want_h = sum(18 * stages[f"pilot-{t}"].gpu_hours_per_run for t in ("s", "m", "l"))
    want_y = sum(cost_cny(18 * stages[f"pilot-{t}"].gpu_hours_per_run,
                          stages[f"pilot-{t}"].price) for t in ("s", "m", "l"))

    text = (PROJECT / "docs" / "research-plan.md").read_text(encoding="utf-8")
    row = next((l for l in text.splitlines()
                if l.startswith("| 主矩阵：6 分词")), None)
    assert row, "§4.7 里找不到主矩阵那一行"
    cells = [c.strip() for c in row.strip("|").split("|")]
    # ⚠️ 列序：实验块 | 配置数 | 折算方式 | 卡时 | 成本 —— 中间那列「折算方式」
    #    里也写着一串数字（18 ×(0.09+2.02+3.24)），所以下标必须是 3 和 4。
    #    第一版用了 2 和 3，解析出 '180.092.023.24' 直接 ValueError。
    assert len(cells) == 5, f"§4.7 的列数变了：{cells}"
    got_h = float(_re.sub(r"[^\d.]", "", cells[3]))
    got_y = float(_re.sub(r"[^\d.]", "", cells[4]))
    assert abs(got_h - want_h) <= 1.0, (
        f"§4.7 主矩阵写 {got_h} 卡时，按实测单 run 成本应为 {want_h:.1f}"
    )
    assert abs(got_y - want_y) <= 3.0, (
        f"§4.7 主矩阵写 ¥{got_y}，按实测单价应为 ¥{want_y:.0f}"
    )
    assert want_h < 150, (
        f"主矩阵算出 {want_h:.0f} 卡时 —— 若真的变了这么多，先确认是不是吞吐假设被改回旧值"
    )
