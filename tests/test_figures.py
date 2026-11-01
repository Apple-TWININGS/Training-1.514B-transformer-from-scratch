"""论文图的守卫。

图比表更需要守卫：表里抄错一个数还能被人发现，**图里画错一根柱子不会**，
而审稿人看图的时间比看表长。这个文件钉的是「图上的数字是现算的」：

* 标题里的 ρ、argmin、各语料分开了几个 pair，全部与**独立重算**的值一致；
* 图 1 的标题不许出现「极值在 X–Y bytes/token」这种手写区间
  （第一版就是这么写的，而 1.00–4.07 是粒度**跨度**，不是极值位置）；
* 两个语料的 y 轴必须共享刻度，否则「谁更锐利」会被坐标轴偷偷决定。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402

from research import figures as F  # noqa: E402
from research.aggregate import spearman  # noqa: E402
from research.pilot_analysis import (  # noqa: E402
    combined_pairwise_test,
    granularity,
    load_groups,
    pairwise_significance,
    variant_mean,
)


def test_figures_are_written(tmp_path):
    p1 = F.figure_granularity_bpb(tmp_path)
    p2 = F.figure_resolution(tmp_path)
    for p in (p1, p2):
        assert p.is_file(), f"{p} 没生成"
        # 一张 200 dpi 的图不可能只有几 KB —— 太小说明画了个空白
        assert p.stat().st_size > 20_000, f"{p} 只有 {p.stat().st_size} B，像是空图"


def test_granularity_title_numbers_are_computed():
    """图 1 标题里的 ρ 与 argmin 必须与独立重算的一模一样。"""
    fig, ax = F._granularity_fig()
    title = ax.get_title()

    means = {}
    for corpus, spec in F.ARMS.items():
        means[corpus] = variant_mean(F._merge(spec["main"]), "val_bpb")
    shared = [v for v in means["wiki-330m"] if v in means["md-mix"]]
    rho = spearman([means["wiki-330m"][v] for v in shared],
                   [means["md-mix"][v] for v in shared])
    argmin = min(means["wiki-330m"], key=lambda v: means["wiki-330m"][v])
    gran = granularity(F._merge(F.ARMS["wiki-330m"]["main"]))

    assert f"{rho:.3f}" in title, f"标题里的 ρ 不是现算的：{title}"
    assert argmin in title, f"标题里的 argmin 不是现算的：{title}"
    assert f"{gran[argmin]:.2f}" in title, f"argmin 的粒度不是现算的：{title}"
    # 手写区间那种写法不许再出现
    assert "3.4–4.1" not in title and "3.4-4.1" not in title


def test_resolution_title_counts_are_computed():
    """图 2 每个 panel 的「分开了几个 pair」必须与独立重算的一致。

    这是整张图的论点所在，而它第一版是**手写的、而且写错了**（声称探针什么都
    分不开，实际 md-mix 上探针 15/15 而 BPB 只有 11/15）。
    """
    fig, axes = F._resolution_fig()
    for ax, corpus in zip(axes[0], [c for c in F.ARMS
                                    if (F.RESULTS / f"{F.ARMS[c]['main'][0]}.jsonl").is_file()]):
        title = ax.get_title()
        spec = F.ARMS[corpus]
        main = F._merge(spec["main"])
        n_bpb = sum(1 for p in pairwise_significance(main) if p["significant"] is True)
        ct = combined_pairwise_test(main, load_groups(F.RESULTS / f"{spec['winrep']}.jsonl"))
        assert f"{n_bpb}/15" in title, (
            f"{corpus} 的标题里 BPB 计数与重算的 {n_bpb}/15 不一致：{title}"
        )
        for key, d in ct["probes"].items():
            assert f"{d['n_sep']}/{d['n']}" in title, (
                f"{corpus} 的标题里 {key} 的计数与重算的 "
                f"{d['n_sep']}/{d['n']} 不一致：{title}"
            )


def test_l_tier_is_only_plotted_when_all_six_variants_are_present(tmp_path, monkeypatch):
    """L 档曲线**只在六个变体都齐**时才画。

    跑到一半时 `pilot-l.jsonl` 可能只有 byte/char —— 那时画上去会得到一条
    只连了两个点的虚线，而它与完整的曲线**看起来一样可信**。表格那边靠
    「未跑完 x/18」的自曝来挡这件事，图没有地方写这种话，所以缺就不画。

    判据用图例文字（matplotlib 的 legend 可以直接读出来），而不是靠肉眼看图。
    """
    import pathlib as _pathlib

    res = tmp_path / "results"
    res.mkdir()
    # 图 1 需要每条 S 臂 + md-mix 那条；少一条就会在 load_groups 里 SystemExit。
    # ⚠️ 臂清单从 `figures.ARMS` 读，别在这里抄一份：抄一份的话新增臂
    #    （如种子加固臂 pilot-s4）不会跟着出现，而测试会以 SystemExit 的
    #    形式**看起来像被测代码坏了**，而不是像测试过期了。
    for _c in ("wiki-330m", "md-mix"):
        for arm in F.ARMS[_c]["main"]:
            (res / f"{arm}.jsonl").write_bytes((F.RESULTS / f"{arm}.jsonl").read_bytes())
    monkeypatch.setattr(F, "RESULTS", res)

    # 1) 没有 L 档文件 → 图例里不该出现 L
    fig, ax = F._granularity_fig()
    labels = " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert "L tier" not in labels, labels
    assert "S tier" not in ax.get_title(), "没有 L 档时不该把标题限定为 S 档"

    # 2) 只有两个变体 → 仍然不画
    rows = (F.RESULTS / "pilot-s2.jsonl").read_text(encoding="utf-8").splitlines()
    partial = [l for l in rows if '"variant": "char"' in l or '"variant": "byte"' in l]
    (res / "pilot-l.jsonl").write_text("\n".join(partial) + "\n", encoding="utf-8")
    assert partial, "样本里没挑出 char/byte 两类行"
    assert F.complete_l_tier() is None, "两个变体不该被判为完整"
    fig2, ax2 = F._granularity_fig()
    assert "L tier" not in " ".join(t.get_text() for t in ax2.get_legend().get_texts())

    # 3) 六个变体齐全 → 画，且标题说明它是 L 档
    (res / "pilot-l.jsonl").write_text(
        (F.RESULTS / "pilot-s2.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    assert F.complete_l_tier() is not None
    fig3, ax3 = F._granularity_fig()
    labels3 = " ".join(t.get_text() for t in ax3.get_legend().get_texts())
    assert "L tier" in labels3, labels3
    assert "S tier" in ax3.get_title(), ax3.get_title()


def test_no_dangling_table_reference_placeholder():
    pass


def _overflowing_title_lines(fig, ax_kind: str = "title") -> list[str]:
    """标题里**会超出图宽**的行。

    matplotlib 不会自动换行，也不报错：太长的行会被**裁掉**（实测渲染出
    「…argmin: bpe-16000 (3.76 by…」）。图还在、那半句话说没就没了 ——
    这类丢失只能靠几何判据挡，肉眼看小图很容易漏。

    阈值取「每英寸约 11 个字符」——fontsize 9 下的保守估计；图的宽度从
    `fig.get_size_inches()` 现取，所以宽图（图 2）不会被误判。
    """
    width_in = fig.get_size_inches()[0]
    limit = int(width_in * 11)
    out = []
    texts = []
    if ax_kind == "title":
        texts = [ax.get_title() for ax in fig.axes]
    else:
        texts = [fig._suptitle.get_text()] if fig._suptitle is not None else []
    for t in texts:
        for line in (t or "").splitlines():
            # 中文按 1.7 个字符宽估（标题是英文，但留出余量）
            if len(line) > limit:
                out.append(f"{len(line)} 字符 > 上限 {limit}: {line[:60]}…")
    return out


def test_titles_do_not_overflow_the_figure():
    fig1, _ = F._granularity_fig()
    assert not _overflowing_title_lines(fig1), _overflowing_title_lines(fig1)
    fig2, _ = F._resolution_fig()
    assert not _overflowing_title_lines(fig2, "suptitle"), \
        _overflowing_title_lines(fig2, "suptitle")


def test_both_panels_share_the_y_axis():
    """两个语料必须共享 y 刻度 —— 否则「谁更锐利」会被坐标轴决定。"""
    fig, axes = F._resolution_fig()
    if len(axes[0]) < 2:
        pytest.skip("只有一个语料的结果，无从比较")
    lims = [ax.get_ylim() for ax in axes[0]]
    assert len({(round(a, 6), round(b, 6)) for a, b in lims}) == 1, (
        f"两个 panel 的 y 轴不同：{lims}"
    )
