"""``data/mnbvc.py`` 的测试。

为什么值得测：MNBVC **每个域的 schema 都不同**（段落列表 / 纯文本 / 嵌套 JSON），
而抽取器写错的表现不是报错 —— 是**静默产出空文本或少了一部分**。
那不报错、只是语料悄悄变小，正是最难发现的一类问题。
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from data.mnbvc import extract_text, iter_documents


def _para(content: str, *, dup: bool = False, cross: bool = False,
          md5: str | None = None) -> dict:
    return {"行号": 0, "是否重复": dup, "是否跨文件重复": cross,
            "md5": md5 or f"h{abs(hash(content)) % 10**8:08d}", "内容": content}


# ---------------------------------------------------------------------------
# 三个 schema 家族
# ---------------------------------------------------------------------------
def test_paragraph_list_family():
    """book / news / wiki：``段落`` 是段落 dict 的列表。"""
    rec = {"是否重复文件": False, "段落": [_para("第一段。"), _para("第二段。")]}
    assert extract_text(rec) == "第一段。\n\n第二段。"


def test_plain_text_family():
    """code：``text`` 直接是字符串（源码），不该被当成段落列表解析。"""
    rec = {"text": "def f():\n    return 1\n", "md5": "abc"}
    assert extract_text(rec) == "def f():\n    return 1\n"


def test_nested_json_family():
    """finance：``text`` 是一段 **JSON 字符串**，里面才是段落列表。

    这是最容易写错的一族 —— 若没识别出来，会把整段 JSON 字面量当正文，
    语料里就全是 `[{"行号": 0, "是否重复": false, ...}]` 这种噪声。
    """
    inner = [_para("公司年度报告正文。"), _para("财务摘要。")]
    rec = {"text": json.dumps(inner, ensure_ascii=False),
           "meta": json.dumps({"文件名": "x.txt"}, ensure_ascii=False)}
    out = extract_text(rec)
    assert out == "公司年度报告正文。\n\n财务摘要。"
    assert "行号" not in out, "把 JSON 字面量当正文了"


def test_nested_json_that_is_not_paragraphs_falls_back_to_plain():
    """``text`` 以 ``[`` 开头但解析后不是段落列表时，应回退成纯文本。"""
    rec = {"text": "[1, 2, 3]"}
    assert extract_text(rec) == "[1, 2, 3]"


def test_law_top_level_detail_family():
    """law：正文在顶层 ``详情``（字符串）。

    旧版对 law 的 8,698 条**全部**返回空串，而 build 的表现是静默跳过整个域 ——
    这个域实测值 12,388,783 字符。
    """
    body = "本院认为，被告人以非法占有为目的，秘密窃取他人财物，其行为已构成盗窃罪。\n\n"
    rec = {"分卷名": "07", "案件id": "4000002", "详情": body * 10}
    assert extract_text(rec) == (body * 10).strip()


def test_math_topic_and_reply_floors_family():
    """math：``主题`` 是标题，正文在各楼层 ``回复[].回复``（BBCode 原样保留）。"""
    rec = {"ID": 1, "主题": "1999年全国高中数学联赛", "来源": "emath", "时间": "20071225",
           "元数据": {"回复数": 5},
           "回复": [{"楼ID": "1", "回复": "[b]已知[/b] a1+...+an = 1", "扩展字段": "{}"},
                    {"楼ID": "2", "回复": "反证法：设存在反例。", "扩展字段": "{}"}]}
    assert extract_text(rec) == (
        "1999年全国高中数学联赛\n\n[b]已知[/b] a1+...+an = 1\n\n反证法：设存在反例。")


def test_alt_families_are_tried_last_so_existing_families_win():
    """⚠️ 新两族必须放在既有三族**之后**，否则既有 7 域的抽取结果就变了。

    这条守卫的形状：造一条同时具备 ``段落`` / ``详情`` / ``回复`` 的记录，
    产出的必须是段落。新增分支若插在前面，这条会红。
    """
    rec = {"段落": [_para("段落正文。")], "详情": "顶层正文。",
           "回复": [{"楼ID": "1", "回复": "楼层。"}]}
    assert extract_text(rec) == "段落正文。"


def test_alt_families_ignore_malformed_shapes():
    """空串 / 空列表 / 楼层不是 dict / 楼层没有 ``回复`` —— 都该产出空串，不是抛异常。"""
    assert extract_text({"详情": "   "}) == ""
    assert extract_text({"回复": []}) == ""
    assert extract_text({"回复": [{"楼ID": "1"}]}) == ""
    assert extract_text({"回复": ["不是 dict"]}) == ""
    assert extract_text({"主题": "只有标题，没有楼层"}) == ""


def test_empty_and_unrecognised_records():
    assert extract_text({}) == ""
    assert extract_text({"是否重复文件": False, "段落": []}) == ""
    # 只有空白的段落要被丢掉
    assert extract_text({"段落": [_para("   "), _para("真正的正文。")]}) == "真正的正文。"


# ---------------------------------------------------------------------------
# 数据集自带的去重与质量标注 —— 用它比自己重做可靠
# ---------------------------------------------------------------------------
def test_duplicate_file_is_dropped():
    assert extract_text({"是否重复文件": True,
                         "段落": [_para("这段不该出现。")]}) == ""


def test_duplicate_paragraphs_are_dropped():
    rec = {"段落": [_para("保留。"), _para("段内重复。", dup=True),
                    _para("跨文件重复。", cross=True)]}
    assert extract_text(rec) == "保留。"


def test_duplicate_paragraphs_can_be_kept_when_asked():
    rec = {"段落": [_para("保留。"), _para("段内重复。", dup=True)]}
    assert extract_text(rec, drop_dup_paragraphs=False) == "保留。\n\n段内重复。"


def test_md5_set_dedups_across_records():
    """跨记录去重 —— 跨域重复是真实存在的（同一篇新闻可能同时进 news 与 wiki）。"""
    seen: set[str] = set()
    a = {"段落": [_para("同一段文字。", md5="deadbeef")]}
    b = {"段落": [_para("同一段文字。", md5="deadbeef")]}
    assert extract_text(a, md5_seen=seen) == "同一段文字。"
    assert extract_text(b, md5_seen=seen) == "", "md5 相同的段落没有被跨记录去重"


# ---------------------------------------------------------------------------
# 目录遍历
# ---------------------------------------------------------------------------
def _write_domain(root: Path, name: str, records: list[dict]) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / "part-0.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_iter_documents_walks_domains_and_filters(tmp_path):
    long_text = "很长的正文。" * 60          # 超过 min_chars
    short_text = "太短。"
    _write_domain(tmp_path, "law", [{"段落": [_para(long_text)]},
                                    {"段落": [_para(short_text)]}])
    _write_domain(tmp_path, "code", [{"text": long_text, "md5": "c1"}])

    docs = list(iter_documents(tmp_path, min_chars=100))
    assert len(docs) == 2, f"应产出 2 篇（短的被滤掉），实际 {len(docs)}"
    assert all(len(d) >= 100 for d in docs)


def test_iter_documents_can_be_limited_to_some_domains(tmp_path):
    long_text = "很长的正文。" * 60
    _write_domain(tmp_path, "law", [{"段落": [_para(long_text)]}])
    _write_domain(tmp_path, "code", [{"text": long_text, "md5": "c1"}])
    assert len(list(iter_documents(tmp_path, min_chars=100))) == 2
    assert len(list(iter_documents(tmp_path, domains=["law"], min_chars=100))) == 1


def test_iter_documents_cross_domain_dedup_can_be_disabled(tmp_path):
    """同一个 md5 出现在两个域：默认去重，关掉后两篇都在。"""
    long_text = "重复的正文。" * 60
    _write_domain(tmp_path, "news", [{"段落": [_para(long_text, md5="same")]}])
    _write_domain(tmp_path, "wiki", [{"段落": [_para(long_text, md5="same")]}])
    assert len(list(iter_documents(tmp_path, min_chars=100))) == 1
    assert len(list(iter_documents(tmp_path, min_chars=100,
                                   cross_domain_dedup=False))) == 2


def test_per_domain_chars_caps_a_long_document_domain(tmp_path):
    """按域字符配额 —— 这是必需品，不是优化。

    实测 finance（公司年报）平均 **141,030 字符/篇**，wiki 只有 **1,287**，
    相差 110 倍。按「篇数」混合的话 finance 会淹没其余域：语料看起来是「多域」的，
    实际上几乎是单一域 —— 而且**不会报错**。

    注意配额的语义：判断发生在**每篇开始前**，所以单篇可以突破配额一次
    （文档不能切分）。现实中配额远大于单篇，这个溢出可以忽略。
    """
    big = "年报正文。" * 1000      # ~5000 字符/篇
    small = "维基条目。" * 40      # ~200 字符/篇
    _write_domain(tmp_path, "finance", [{"段落": [_para(big, md5=f"f{i}")]}
                                        for i in range(20)])
    _write_domain(tmp_path, "wiki", [{"段落": [_para(small, md5=f"w{i}")]}
                                     for i in range(20)])

    quota = 20_000
    docs = list(iter_documents(tmp_path, min_chars=100, per_domain_chars=quota))
    fin = sum(len(d) for d in docs if "年报" in d)
    wik = sum(len(d) for d in docs if "维基" in d)

    # finance 被配额截住（允许单篇溢出）
    assert fin <= quota + 6_000, f"finance 没被配额截住：{fin}"
    # wiki 总量（约 4000）远小于配额，应当**全部保留**，不被 finance 挤掉
    assert wik > 3_000, f"wiki 被 finance 挤没了：{wik}"
    assert fin / max(wik, 1) < 8, f"配额没有起到平衡作用：finance={fin}, wiki={wik}"


def test_without_quota_the_long_docs_dominate(tmp_path):
    """反例：不设配额时，长篇域会主导 —— 这正是配额存在的理由。

    这条不是凑数：它证明上面那条测试测的是真问题（配额真的在起作用），
    而不是一个碰巧通过的断言。
    """
    big = "年报正文。" * 1000
    small = "维基条目。" * 40
    _write_domain(tmp_path, "finance", [{"段落": [_para(big, md5=f"f{i}")]}
                                        for i in range(20)])
    _write_domain(tmp_path, "wiki", [{"段落": [_para(small, md5=f"w{i}")]}
                                     for i in range(20)])
    docs = list(iter_documents(tmp_path, min_chars=100))
    fin = sum(len(d) for d in docs if "年报" in d)
    wik = sum(len(d) for d in docs if "维基" in d)
    assert fin > 20 * wik, (
        f"构造的反例没成立（finance={fin}, wiki={wik}）—— 配额的必要性论证要重看"
    )


def test_mnbvc_source_is_registered_as_main_tier():
    """登记表里 MNBVC 必须 obtainable —— 否则 as main 会被 assert_main_tier 拦下。

    反过来也重要：**不能标成 redistributable**。数据集卡片声明 MIT，但它聚合的是
    抓取来的混合来源（判决文书、年报、代码、新闻），«聚合体声明 MIT» 不等于
    底层每一篇都可再分发。
    """
    from data.sources import get

    spec = get("mnbvc")
    assert spec.obtainable is True, "MNBVC 在 HF 上人人可取，obtainable 应为真"
    assert spec.redistributable is False, "我们只取用、不自行转发，不应标可再分发"
    assert spec.tier == "main"
    assert "hf-mirror" in spec.requires or "hf-mirror" in spec.note
