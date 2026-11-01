"""``data/decomposition.py`` 的守卫：IDS 解析与展开。

每条测试都对应一个**真实踩过的坑**，而且每个坑的失败形态都与病因无关：

1. 字段搬了家（Unicode 15.1 把 ``kRSUnicode`` 从 ``Unihan_RadicalStrokeCounts.txt``
   挪到 ``Unihan_IRGSources.txt``）→ 照文件名猜的结果是**解析出 0 个字且不报错**。
2. 层数差一层：``max_depth=1`` 实际拆了两层，单元从「部件」掉到「笔画」
   —— 而区分这个正是子字符基线的意义。
3. 部件里也有逗号（嵌套表达式），按 ``split(",")`` 会切碎部件，而结果看起来
   「也有分解」。
4. 上游表里有落在**代理区**的码点，``chr()`` 照单全收 → 写表时崩在
   ``surrogates not allowed``（报错指向文件系统，真凶是数据）。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data import decomposition as D  # noqa: E402

TABLE = PROJECT / "data" / "decomposition-ids.tsv"


def test_parse_accepts_both_key_forms():
    """键既可能是十进制码点，也可能是字符本身。

    只认一种会**静默丢掉一半表**（实测：另一种形式有 74,751 行）。
    """
    lines = [
        "# 注释",
        "10001:ra(㇑)",          # 十进制码点
        "⺀:rd(㇔)",              # 字符本身
        "U+4E00\tkRSUnicode\t1.0",  # 别的格式（应被忽略而不是崩）
        "",
    ]
    t = D.parse_ids(lines)
    assert t[10001] == "ra(㇑)"
    assert t[ord("⺀")] == "rd(㇔)"
    assert len(t) == 2, t


def test_split_components_respects_nesting():
    """部件里的逗号不能当分隔符 —— 必须按括号深度切。"""
    assert D.split_components("a(氵,又)") == ["氵", "又"]
    assert D.split_components("d(37044,子)") == ["37044", "子"]
    # 嵌套：中间的部件自己带括号
    assert D.split_components("a(d(亠,口),儿)") == ["d(亠,口)", "儿"]
    assert D.split_components("me(㇐)") == ["㇐"]


def test_expand_depth_is_levels_not_recursions():
    """``max_depth=1`` = 只拆一层，部件即终端。

    ⚠️ 第一版写成 ``depth > 0`` 才递归，于是 1 层实际拆了 2 层：
    ``汉`` 变成 ``['⺀','㇀','㇇','㇏']``（笔画）。差一层看起来「也有分解」，
    但单元从部件掉到笔画 —— 那正是这条基线要区分的东西。
    """
    table = {ord("汉"): "a(氵,又)", ord("氵"): "d(⺀,㇀)", ord("又"): "lock(㇇,㇏)"}
    assert D.expand_ids(ord("汉"), table, 1) == ["氵", "又"]
    deeper = D.expand_ids(ord("汉"), table, 2)
    assert deeper == ["⺀", "㇀", "㇇", "㇏"], deeper
    assert D.expand_ids(ord("汉"), table, 0) == ["汉"]


def test_expand_never_returns_empty():
    """展开成空不能当成「这个部件不存在」而丢掉 —— 实测 ``汉`` 曾整串变空。"""
    table = {ord("汉"): "a(氵,又)", ord("氵"): "d()", ord("又"): "x()"}
    out = D.expand_ids(ord("汉"), table, 2)
    assert out, "展开结果为空 —— 说明空的子展开被静默丢了"
    assert all(u for u in out), out


def test_safe_chr_rejects_surrogates():
    """代理区码点必须降级成可见标记，而不是生成孤立代理字符。"""
    assert D._safe_chr(0xDE27).startswith("<")
    assert D._safe_chr(ord("汉")) == "汉"
    assert D._safe_chr(0x110000).startswith("<")


def test_derived_table_is_present_and_shaped_right():
    """派生表要入库、要用（无网络也能跑实验），且行格式正确。"""
    assert TABLE.is_file(), f"缺少 {TABLE}（生成见 data/decomposition.py 的用法）"
    text = TABLE.read_text(encoding="utf-8")
    assert "Apache-2.0" in text or "cjk-decomp" in text, "派生表必须带上游许可声明"
    codec_rows = [l for l in text.splitlines()
                  if l.strip() and not l.startswith("#") and not l.startswith("char\t")]
    assert len(codec_rows) > 5000, f"表里只有 {len(codec_rows)} 行，像是没建全"
    for line in codec_rows[:200]:
        cells = line.split("\t")
        assert len(cells) == 2, line
        assert len(cells[0]) == 1, f"第一列应是单个字：{line!r}"
        assert cells[1].strip(), f"第二列（部件）为空：{line!r}"
