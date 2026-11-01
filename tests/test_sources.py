"""``data/sources.py`` 与分层强制的单元测试（不联网）。

核心保护：**不可获取的来源不得进入主语料**。这条规则若失效，
论文的主实验就无法被第三方复现 —— 这是审稿人第一轮就会毙掉的问题。
"""

from __future__ import annotations

import pytest

from data.pipeline import CorpusSpec
from data.sources import (
    REGISTRY,
    TierError,
    _html_to_text,
    _strip_gutenberg_boilerplate,
    assert_main_tier,
    get,
    main_sources,
    panel_sources,
    summarize,
)


# ---------------------------------------------------------------------------
# 登记表
# ---------------------------------------------------------------------------
def test_registry_has_both_tiers():
    assert main_sources(), "主语料候选不能为空"
    assert panel_sources(), "辅助域不能为空"
    assert set(main_sources()) | set(panel_sources()) == set(REGISTRY)


def test_every_source_declares_license_and_note():
    for key, spec in REGISTRY.items():
        assert spec.license, f"{key} 缺少 license"
        assert spec.note, f"{key} 缺少说明"
        assert spec.name


def test_tier_is_derived_from_obtainable():
    for key, spec in REGISTRY.items():
        assert spec.tier == ("main" if spec.obtainable else "panel")


def test_known_public_sources_are_obtainable_and_redistributable():
    for key in ("gutendex-zh", "wikisource-zh", "wikipedia-zh", "d2l-zh"):
        s = get(key)
        assert s.obtainable, f"{key} 应可获取"
        assert s.redistributable, f"{key} 应是可再分发的公版/开源内容"


def test_thu_repo_is_obtainable_but_not_redistributable():
    """公开 GitHub 仓库：别人拿得到（可复现），但我们不能打包再发布文本。"""
    s = get("thu-course-repo")
    assert s.obtainable is True
    assert s.redistributable is False


def test_private_sources_are_not_obtainable():
    for key in ("bilibili-column", "xuetangx-notes", "local-pdf-html", "commercial-books"):
        assert not get(key).obtainable, f"{key} 不应可获取"


def test_arxiv_marked_unavailable():
    assert not get("arxiv").obtainable, "arXiv 当前 406 不可用，且为英文，不应进主语料"


def test_unknown_source_raises():
    with pytest.raises(KeyError, match="未知来源"):
        get("no-such-source")


def test_summarize_lists_all():
    text = summarize()
    for key in REGISTRY:
        assert key in text


# ---------------------------------------------------------------------------
# 分层强制
# ---------------------------------------------------------------------------
def test_assert_main_tier_accepts_public_sources():
    assert_main_tier(["gutendex-zh", "wikisource-zh", "d2l-zh"])


def test_assert_main_tier_rejects_private_source():
    with pytest.raises(TierError, match="不能进主语料"):
        assert_main_tier(["gutendex-zh", "bilibili-column"])


def test_assert_main_tier_rejects_commercial_books():
    with pytest.raises(TierError):
        assert_main_tier(["commercial-books"])


def test_corpus_spec_enforces_tier_at_construction():
    """tier=main + 私有来源 → 构造 CorpusSpec 时就要报错，不能等到训练完。"""
    with pytest.raises(TierError):
        CorpusSpec(
            source="混入自有材料",
            target_tokens=10**6,
            sources=["gutendex-zh", "local-pdf-html"],
            tier="main",
        )


def test_corpus_spec_allows_private_sources_in_panel():
    spec = CorpusSpec(
        source="辅助域",
        target_tokens=10**6,
        sources=["local-pdf-html", "bilibili-column"],
        tier="panel",
    )
    assert spec.tier == "panel"


def test_corpus_spec_rejects_bad_tier():
    with pytest.raises(ValueError, match="tier 必须是"):
        CorpusSpec(source="x", target_tokens=10**6, tier="main-ish")


def test_corpus_version_includes_sources_and_tier():
    a = CorpusSpec(source="x", target_tokens=10**6, sources=["gutendex-zh"], tier="main")
    b = CorpusSpec(source="x", target_tokens=10**6, sources=["d2l-zh"], tier="main")
    c = CorpusSpec(source="x", target_tokens=10**6, sources=["gutendex-zh"], tier="panel")
    assert a.version() != b.version(), "换来源必须改变语料版本"
    assert a.version() != c.version(), "换层级必须改变语料版本"


# ---------------------------------------------------------------------------
# 文本清洗
# ---------------------------------------------------------------------------
def test_gutenberg_boilerplate_is_stripped():
    raw = (
        "Header junk\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\n"
        "正文第一段。\n正文第二段。\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\n"
        "License junk"
    )
    out = _strip_gutenberg_boilerplate(raw)
    assert out == "正文第一段。\n正文第二段。"
    assert "License junk" not in out
    assert "Header junk" not in out


def test_gutenberg_strip_noop_without_markers():
    assert _strip_gutenberg_boilerplate("纯正文") == "纯正文"


def test_html_to_text_drops_scripts_and_styles():
    raw = (
        "<html><head><style>p{color:red}</style>"
        "<script>var x=1;</script></head>"
        "<body><nav>导航</nav><p>正文一</p><p>正文二</p></body></html>"
    )
    out = _html_to_text(raw)
    assert "正文一" in out and "正文二" in out
    assert "var x=1" not in out
    assert "color:red" not in out
    assert "导航" not in out


# ---------------------------------------------------------------------------
# 本地抽取（含扫描件报告）
# ---------------------------------------------------------------------------
def test_local_text_files_reads_txt_and_md(tmp_path):
    from data.sources import local_text_files

    (tmp_path / "a.txt").write_text("第一篇文档内容。", encoding="utf-8")
    (tmp_path / "b.md").write_text("# 第二篇\n正文。", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("第三篇。", encoding="utf-8")
    docs = list(local_text_files(tmp_path))
    assert len(docs) == 3
    assert any("第一篇" in d for d in docs)


def test_local_text_files_skips_junk_dirs(tmp_path):
    from data.sources import local_text_files

    junk = tmp_path / "node_modules" / "pkg"
    junk.mkdir(parents=True)
    (junk / "x.txt").write_text("不应被读到", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("应被读到", encoding="utf-8")
    docs = list(local_text_files(tmp_path))
    assert docs == ["应被读到"]
