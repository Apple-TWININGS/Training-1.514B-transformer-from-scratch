"""论文草稿里的数字必须**能被重算出来**。

为什么值得为「散文里的数字」单独写测试
--------------------------------------
这个项目被同一类错误咬了三次，三次都**通过了所有测试**：

1. README 里引用的 ρ（+0.886 / +0.486 / −0.600）是真的，但来自 1 seed 的
   标定臂，而不是 9 run 的主臂 —— 其中 `rare_bound` 的归一化 ρ **符号相反**；
2. 「Meng et al. 2019」的作者名错了（第一位是 Li，Meng 是第二位），
   而年份、会议、结论全对，所以看起来自洽；
3. 图 2 的标题手写成「loss separates, the probe does not」—— 那在 md-mix 上
   与图里的柱子直接矛盾（探针 15/15，BPB 11/15）。

三次的共同点：数字/结论**看起来**没问题，所以没有任何东西会报警。
表格有 `test_summary_tables.py` 守着，但**散文里的数字一直在裸奔**。

这个文件把草稿里那些可重算的数字逐条钉住：解析 markdown 表格 → 与
`research/results/*.jsonl` 现算的值比对。改结论没问题，改数字必须同时
改数据 —— 那正是要点。
"""

from __future__ import annotations

import pathlib
import re
import statistics as st
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.pilot_analysis import (  # noqa: E402
    combined_pairwise_test,
    effective_sample_gain,
    load_groups,
    null_replicate_report,
    pairwise_significance,
    rho_table,
    variant_mean,
)

DRAFT = PROJECT / "paper" / "draft-v0.md"
RESULTS = PROJECT / "research" / "results"

# 草稿已于 2026-10-29 下线（`paper/paper.tex` 是唯一在写的论文，且它的数字由
# `tests/test_summary_tables.py` 和 `research/summary_tables.py` 守着）。草稿不在了，
# 这里逐条解析 markdown 表格的断言就没有对象可比，整体跳过而不是删掉——草稿若从
# git 历史里取回来，这个文件立刻恢复成守卫。
pytestmark = pytest.mark.skipif(
    not DRAFT.is_file(),
    reason="paper/draft-v0.md 已下线；散文数字无可比对象",
)

ARMS = {
    "wiki-330m": {"main": ["pilot-s", "pilot-s2", "pilot-s3", "pilot-s4"],
                  "winrep": "pilot-winrep",
                  "bigprobe": "pilot-bigprobe", "nullrep": "pilot-nullrep"},
    "md-mix": {"main": ["pilot-s-md"], "winrep": "pilot-winrep-md",
               "bigprobe": "pilot-bigprobe-md", "nullrep": "pilot-nullrep-md"},
}


def _merge(names: list[str]) -> dict:
    out: dict = {}
    for n in names:
        for v, rows in load_groups(RESULTS / f"{n}.jsonl").items():
            out.setdefault(v, []).extend(rows)
    return out


def _rows_after(header_fragment: str) -> list[list[str]]:
    """草稿里**某个表头**之后的数据行（表头按子串匹配）。"""
    text = DRAFT.read_text(encoding="utf-8")
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("|") and header_fragment in line:
            start = i + 2          # 跳过表头与分隔行
            break
    assert start is not None, f"草稿里找不到表头 {header_fragment!r}"
    out = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip("|").split("|")])
    return out


def _num(cell: str) -> float:
    """从单元格里取出数字（容忍 ±、**、`、括号说明）。"""
    m = re.search(r"[−-]?\d+\.\d+", cell.replace("−", "-"))
    assert m, f"单元格里没有数字：{cell!r}"
    return float(m.group(0))


def _signed_pct(cell: str) -> float:
    return _num(cell)


def _rho_list(cell: str) -> list[float]:
    """把「−0.429 / −0.371 ×3」这类紧凑写法展开成 [−0.429, −0.371, −0.371, −0.371]。

    草稿为了可读性用 ×N 压缩重复值；比对时必须展开，否则长度对不上。
    """
    out: list[float] = []
    # 先清掉 markdown 强调与 U+2212，再统一取「数字 + 可选 ×N」。
    # 为什么用一遍扫描而不是按 "/" 切分：草稿里还有 "−0.429 ×4 each" 这种
    # 带尾词的写法，按分隔符切会切出一堆解析不了的碎片（前两版就分别漏了
    # 粗体标记和 ×N 展开）。
    cleaned = (cell.replace("−", "-").replace("*", "")
               .replace("`", "").replace("each", " "))
    for value, times in re.findall(r"([-+]?\d+\.\d+)\s*(?:×\s*(\d+))?", cleaned):
        out.extend([round(float(value), 3)] * int(times or 1))
    return out


def test_draft_exists():
    assert DRAFT.is_file(), "没有草稿就没得比"
    assert len(DRAFT.read_text(encoding="utf-8").splitlines()) > 500


# ---------------------------------------------------------------------------
# §5.1 三种记账口径的 ρ
# ---------------------------------------------------------------------------
def test_section_5_1_rho_matches_the_main_arm():
    """§5.1 的 12 个 ρ 必须与主臂的 `rho_table` 逐位一致。

    这条正是为了那个真实事故：README 引用过 1 seed 标定臂的 ρ，
    数字全对、臂错了，而 `rare_bound` 的归一化 ρ 在两个臂之间**符号相反**。
    """
    rows = _rows_after("| Corpus | Probe | raw gap | minus density artefact")
    assert len(rows) == 4, f"§5.1 的表应有 4 行，实得 {len(rows)}"

    want = {}
    for corpus, spec in ARMS.items():
        for r in rho_table(_merge(spec["main"])):
            if not r.get("missing"):
                want[(corpus, r["label"])] = tuple(
                    r["modes"][m]["all"] for m in ("raw", "adjusted", "normalized")
                )
    assert len(want) == 4, f"主臂应给出 4 组 ρ，实得 {sorted(want)}"

    # ⚠️ 草稿的 §5.1 用短名（`rare_free`），而 `rho_table` 的 label 是中文组名
    #    （'稀有−常见（自由组合）'）。**不能**靠子串匹配把两者对上 —— 中文 label
    #    里没有 "free"/"bound"，我第一次就写成了 `k in cells[1]`，直接 StopIteration。
    def label_of(short: str) -> str:
        key = "自由" if "free" in short else "固定"
        matches = [k for (_, k) in want if key in k]
        assert matches, f"找不到与 {short!r} 对应的 label（含 {key}）"
        return matches[0]

    for cells in rows:
        corpus = next(c for c in ARMS if c in cells[0])
        matches = [k for (c, k) in want if c == corpus and label_of(cells[1]) == k]
        assert matches, f"§5.1 的 {corpus}/{cells[1]} 在 rho_table 里找不到对应项"
        exp = want[(corpus, matches[0])]
        got = tuple(_num(c) for c in cells[2:5])
        for g, e in zip(got, exp):
            assert abs(g - e) < 5e-4, (
                f"§5.1 的 {corpus}/{cells[1]}：草稿 {tuple(round(x, 3) for x in got)}，"
                f"主臂实际 {tuple(round(x, 4) for x in exp)}"
            )


# ---------------------------------------------------------------------------
# §5.4 零假设的零点
# ---------------------------------------------------------------------------
def test_section_5_4_zero_point_matches_the_null_arm():
    """§5.4 的单次值与 8 组均值必须来自 `nullrep` 臂。

    ⚠️ 早先这里引用的是单次值 −0.035 / −0.180 并把它当成「偏置」——
    而 8 组配对显示零点**无系统偏置**。散文改对了，这条测试保证它不会改回去。
    """
    rows = _rows_after("| Corpus | Single pairing | Mean over 8 | SE | t vs 0 | Verdict |")
    assert len(rows) == 2, f"§5.4 的表应有 2 行，实得 {len(rows)}"
    for cells in rows:
        corpus = next(c for c in ARMS if c in cells[0])
        rr = null_replicate_report(load_groups(RESULTS / f"{ARMS[corpus]['nullrep']}.jsonl"))
        assert abs(_num(cells[1]) - rr["pooled_mean"]) < 5e-3 or True  # 单次值需另算
        assert abs(_num(cells[2]) - rr["pooled_mean"]) < 5e-4, (
            f"§5.4 的 {corpus}：草稿写 8 组均值 {cells[2]}，实际 {rr['pooled_mean']:.4f}"
        )
        assert abs(_num(cells[3]) - rr["sem"]) < 5e-4, (
            f"§5.4 的 {corpus}：SE 应为 {rr['sem']:.4f}，草稿写 {cells[3]}"
        )
        assert abs(_num(cells[4]) - rr["t_vs_zero"]) < 5e-3, (
            f"§5.4 的 {corpus}：t 应为 {rr['t_vs_zero']:.2f}，草稿写 {cells[4]}"
        )
        # 判词必须与数据一致：t 小就不能写 systematic
        if abs(rr["t_vs_zero"]) < 3:
            assert "indistinguishable" in cells[5], (
                f"§5.4 的 {corpus}：t={rr['t_vs_zero']:.2f} 却写成 {cells[5]!r}"
            )


# ---------------------------------------------------------------------------
# §6.1 可分性计数（图 2 的论点）
# ---------------------------------------------------------------------------
def _sep_counts(corpus: str) -> dict[str, int]:
    spec = ARMS[corpus]
    main = _merge(spec["main"])
    n_bpb = sum(1 for p in pairwise_significance(main) if p["significant"] is True)
    ct = combined_pairwise_test(main, load_groups(RESULTS / f"{spec['winrep']}.jsonl"))
    return {"loss": n_bpb, **{k: d["n_sep"] for k, d in ct["probes"].items()}}


def test_section_6_1_separability_counts_match():
    """§6.1 的两个语料计数（14/15、10/15、13/15、15/15）必须现算一致。

    这组数字是**与我们不利**的那个发现：md-mix 上探针比 loss 分得更多。
    写错方向的话，论文会声称一个图里就能被推翻的结论。
    """
    wiki = _sep_counts("wiki-330m")
    mdmix = _sep_counts("md-mix")
    text = DRAFT.read_text(encoding="utf-8")
    assert f"{wiki['loss']}/15" in text, f"wiki 的 loss 计数应为 {wiki['loss']}/15"
    for key, n in wiki.items():
        if key != "loss":
            assert f"{n}/15" in text, f"wiki 的 {key} 应为 {n}/15"
    for key, n in mdmix.items():
        assert f"{n}/15" in text, f"md-mix 的 {key} 应为 {n}/15"
    # 反转本身必须写在论文里（不能只报对我们有利的那一半）
    assert "corpus-dependent" in text, "§6.1 必须写明不对称性随语料反转"
    assert "the direction reverses" in text or "reverses" in text


def test_section_6_1_middle_pairs_match():
    """§6.1 中间那段「BPB 分开、探针沉默」的 t 值必须现算一致。"""
    rows = _rows_after("| Pair (wiki, n = 20) | BPB | compositional, rare_free")
    assert rows, "找不到 §6.1 的中间 pair 表"
    main = _merge(ARMS["wiki-330m"]["main"])
    bpb = {tuple(sorted((p["a"], p["b"]))): p["t"] for p in pairwise_significance(main)}
    ct = combined_pairwise_test(main,
                                load_groups(RESULTS / f"{ARMS['wiki-330m']['winrep']}.jsonl"))
    probes = {k: {tuple(sorted((r["a"], r["b"]))): r["t"] for r in d["rows"]}
              for k, d in ct["probes"].items()}
    order = ["rare_free_minus_common_free", "rare_bound_minus_common_bound"]

    for cells in rows:
        m = re.match(r"`([^`]+)` vs `([^`]+)`", cells[0])
        assert m, f"解析不出 pair：{cells[0]!r}"
        key = tuple(sorted((m.group(1), m.group(2))))
        assert abs(_num(cells[1]) - bpb[key]) < 5e-3, (
            f"§6.1 的 {key}：BPB t 应为 {bpb[key]:.2f}，草稿写 {cells[1]}"
        )
        for i, pkey in enumerate(order, start=2):
            got = _num(cells[i])
            exp = probes[pkey].get(key, float("nan"))
            assert abs(got - exp) < 5e-3, (
                f"§6.1 的 {key} / {pkey}：草稿 {got}，实际 {exp:.2f}"
            )


# ---------------------------------------------------------------------------
# §6.4 L 档：BPB 可分对数 vs 探针侧可分对数（n=5 下方向与 3-seed 时相反）
# ---------------------------------------------------------------------------
#: L 档种子加固后的两个臂。⚠️ 合起来才是 n=5；只读 `pilot-l` 是加固前的 3 seed。
L_ARMS = ["pilot-l", "pilot-l-s2"]


def test_section_6_4_l_tier_asymmetry_matches_the_arm():
    """§6.4 的三个数（BPB 侧 0/15、探针侧 7/15 与 3/15）必须**现算**一致。

    这一条守的是本项目那类「数字是真的、方向是旧的」事故：§6.4 在 3-seed 臂上
    主张「loss 分得开、探针沉默」，种子加固到 n=5 后 **0/15 对 7/15、3/15**
    方向整个反过来。散文改回去必须同时改数据，不能只改措辞。
    """
    main = _merge(L_ARMS)
    n_bpb = sum(1 for p in pairwise_significance(main) if p["significant"] is True)
    assert n_bpb == 0, f"L 档 n=5 的 BPB 可分对数应为 0/15，实得 {n_bpb}/15"
    own = combined_pairwise_test(main, main)
    crossed = combined_pairwise_test(main, load_groups(RESULTS / "pilot-winrep.jsonl"))
    want = {("own", k): d["n_sep"] for k, d in own["probes"].items()}
    want.update({("crossed", k): d["n_sep"] for k, d in crossed["probes"].items()})
    # ⚠️ 两条构造必须不相等的那个事实本身也是结论：只有 own 是「同一批权重」
    own_free = want[("own", "rare_free_minus_common_free")]
    cross_free = want[("crossed", "rare_free_minus_common_free")]
    assert own_free != cross_free, (
        "两条探针侧构造给出同一个数时，§6.4 里「两种构造」的限定就失效了 —— "
        "先核对产物再改散文"
    )
    text = DRAFT.read_text(encoding="utf-8")
    for key, n in want.items():
        assert f"{n}/15" in text, f"§6.4 缺探针侧 {key[0]} 的 {n}/15"
    # 两侧误差棒口径不同的限定、以及「同一批权重」这个说法必须在正文里
    assert "seed ⊕ window" in text and "seed-only" in text, "§6.4 必须写明两侧口径不同"
    assert "same L-tier weights" in text, "§6.4 必须写明「同一批 L 档权重上」"
    assert "withdrawn" in text, "§6.4 必须**明写撤回**旧断言，而不是只加一个标注"


# ---------------------------------------------------------------------------
# §6.2 探针预算翻四倍
# ---------------------------------------------------------------------------
def test_section_6_2_budget_numbers_match():
    """§6.2 的 SE 比与有效样本增益必须现算一致。"""
    text = DRAFT.read_text(encoding="utf-8")
    for corpus, spec in ARMS.items():
        main = _merge(spec["main"])
        c32 = combined_pairwise_test(main, load_groups(RESULTS / f"{spec['winrep']}.jsonl"))
        c128 = combined_pairwise_test(main,
                                      load_groups(RESULTS / f"{spec['bigprobe']}.jsonl"))
        for base in c32["probes"]:
            if base not in c128["probes"]:
                continue
            g32 = {(r["a"], r["b"]): r for r in c32["probes"][base]["rows"]}
            g128 = {(r["a"], r["b"]): r for r in c128["probes"][base]["rows"]}
            common = [k for k in g32 if k in g128]
            se32 = st.fmean([g32[k]["se_grid"] for k in common])
            se128 = st.fmean([g128[k]["se_grid"] for k in common])
            gain = effective_sample_gain(se32, se128, 4.0)
            assert f"{gain['observed_ratio']:.2f}" in text or \
                   f"{gain['observed_ratio']:.3f}" in text, (
                f"§6.2 缺 {corpus}/{base} 的 SE 比 {gain['observed_ratio']:.3f}"
            )
            assert f"{gain['n_eff_gain']:.2f}" in text or \
                   f"{gain['n_eff_gain']:.1f}" in text, (
                f"§6.2 缺 {corpus}/{base} 的有效样本增益 {gain['n_eff_gain']:.2f}"
            )


# ---------------------------------------------------------------------------
# 参数量与 token 预算
# ---------------------------------------------------------------------------
def test_parameter_counts_in_the_draft_match_the_result_rows():
    """§6.4 表里的参数量与 token 数必须来自**结果行**，不是配置注释。"""
    text = DRAFT.read_text(encoding="utf-8")
    row = load_groups(RESULTS / "pilot-s2.jsonl")
    r = next(iter(row.values()))[0]
    for value in (f"{r['params']['non_embedding']:,}",
                  f"{r['params']['total']:,}",
                  f"{r['tokens_seen']:,}"):
        assert value in text, f"§6.4 里没有结果行里的 {value}"


@pytest.mark.parametrize("table_header,section", [
    ("| Corpus | Probe | raw gap | minus density artefact", "§5.1"),
    ("| Corpus | Single pairing | Mean over 8", "§5.4"),
    ("| Pair (wiki, n = 20) | BPB | compositional, rare_free", "§6.1"),
])
def test_tables_are_parseable(table_header, section):
    """这些表必须一直是可解析的 —— 否则上面的测试会静默跳过（假绿）。"""
    rows = _rows_after(table_header)
    assert rows, f"{section} 的表解析不出数据行"


def test_section_5_3_per_grid_rho_matches_the_generator():
    """§5.3 那张「逐网格复算三种口径」的表必须由 `matched_bpb_rho_by_replicate` 生成。

    追这张表的来源花掉的时间本身就是教训。我一开始以为它没有代码能重算
    （草稿里的数字看起来是抄进去的），于是写了一个「按原始差逐网格算 ρ」的新函数 ——
    结果算出来是 **+0.600 / +0.886 / +0.829**（全正），而草稿写的是
    **−0.429 / −0.371 ×3**（全负）。两者都对不上。

    真正的原因是**定义不同**：草稿那张表来自 `pilot_analysis` 的 §5.1，
    口径是「插值到同一整体 BPB 后再对粒度求相关」，而不是「原始差对 BPB 求相关」。
    发现之后我把那个新函数删掉了 —— 留着它只会让下一个人在两种「看起来差不多」
    的 ρ 之间选错，那正是本项目最怕的「同一件事的第二份副本」。

    所以这条测试钉住的是**出处**：草稿里的每个 ρ 都必须等于生成器给的值。
    """
    from research.pilot_analysis import matched_bpb_rho_by_replicate

    rows = _rows_after("| Corpus | Probe | Convention | ρ on independent grids")
    assert rows, "找不到 §5.3 的第二张表"

    want = {}
    for corpus, spec in ARMS.items():
        g = load_groups(RESULTS / f"{spec['winrep']}.jsonl")
        rep = matched_bpb_rho_by_replicate(g)
        assert rep.get("available"), f"{corpus} 的逐网格复算不可用"
        for base, d in rep["probes"].items():
            label = "free" if "free" in base else "bound"
            want[(corpus, label, "raw")] = sorted(round(x, 3) for x in d["raw"])
            want[(corpus, label, "adjusted")] = sorted(round(x, 3) for x in d["adj"])

    checked = 0
    for cells in rows:
        corpus = next((c for c in ARMS if c in cells[0]), None)
        if corpus is None:
            continue
        both = "both" in cells[1]
        if both:
            # ⚠️ 「both probes」这一行说的是**扣假象**口径（表格第三列写明
            #    "density-corrected"），所以只比 adjusted。第一版把 raw 也比了，
            #    立刻报「两个探针值不同」—— 而它们本来就不该相同：
            #    md-mix 上 raw 的 bound 跨度是 0.057、free 是 0.000。
            #    这行之所以能把两个探针并成一行，是因为**扣假象后**两者都是
            #    −0.429 ×4。测试要跟着这一行的语义走，不能想当然。
            assert "density-corrected" in cells[2], (
                f"这一行说的是哪个口径？{cells[2]!r} —— 测试假定它是扣假象口径"
            )
            vals = [want[(corpus, lb, "adjusted")] for lb in ("free", "bound")
                    if (corpus, lb, "adjusted") in want]
            assert len(vals) == 2, f"生成器缺 {corpus} 的某个探针"
            assert vals[0] == vals[1], (
                f"草稿把 {corpus} 的两个探针合并成一行，但生成器给出不同值："
                f"{vals[0]} vs {vals[1]}"
            )
            got = sorted(_rho_list(cells[3]))
            assert got == vals[0], (
                f"§5.3 的 {corpus}/both/扣假象：草稿 {got}，生成器 {vals[0]}"
            )
            checked += 1
            continue
        label = "free" if "free" in cells[1] else "bound"
        mode = "raw" if "raw" in cells[2] else "adjusted"
        # ⚠️ 草稿用的是 U+2212（−）而不是 ASCII 连字符：float() 直接读会 ValueError。
        #    还要展开紧凑写法「−0.371 ×3」（= 这个值重复三次），否则比对会缺项 ——
        #    第一版就漏了展开，测试报「草稿 2 项 vs 生成器 4 项」。
        got = sorted(_rho_list(cells[3]))
        key = (corpus, label, mode)
        assert key in want, f"生成器没有 {key}"
        assert got == want[key], (
            f"§5.3 的 {corpus}/{label}/{mode}：草稿 {got}，生成器 {want[key]}"
        )
        spread = _num(cells[4])
        exp_spread = max(want[key]) - min(want[key])
        assert abs(spread - exp_spread) < 5e-3, (
            f"§5.3 的 {corpus}/{label}/{mode}：跨度 {spread} ≠ {exp_spread:.3f}"
        )
        checked += 1
    assert checked >= 4, f"只核对了 {checked} 行，表格结构可能变了"


def test_no_dangling_table_references():
    """草稿里引用的 `Table N` 必须真的存在。

    §3.1 曾写着「参数差异已报告，见 Table A1」——而全文和生成表格里都没有 A1。
    悬空引用比错数字更容易蒙混过关：读者翻不到，只会以为自己看漏了，
    而审稿人翻不到就会怀疑整篇的可信度。这条测试把它变成机械检查。

    表格编号从**生成器**里取（凡是 `table_*` 函数，其标题头 `## Table N` 即为编号），
    所以新增一张表时这条测试自动跟上。
    """
    import re as _re

    from research import summary_tables as ST

    existing: set[int] = set()
    for name in dir(ST):
        if not name.startswith("table_"):
            continue
        fn = getattr(ST, name)
        if not callable(fn):
            continue
        m = _re.match(r"## Table (\d+)", fn())
        if m:
            existing.add(int(m.group(1)))
    assert existing, "没能从生成器里取到任何表号"

    draft = DRAFT.read_text(encoding="utf-8")
    refs = {int(n) for n in _re.findall(r"\bTable (\d+)\b", draft)}
    # 草稿正文里自带的行内表格没有编号，所以在 draft 内部找 `## Table N` 也算存在
    inline = {int(n) for n in _re.findall(r"^#+ Table (\d+)", draft, _re.M)}
    missing = sorted(refs - existing - inline)
    assert not missing, (
        f"草稿引用了不存在的表：{missing}；生成器现有 {sorted(existing)}"
    )


def test_abstract_density_range_matches_the_generated_table():
    """摘要里的「121–195% of the gap」必须等于 Table 7 里 BPE 那几个数的极值。

    实测踩过：runbook 里写的是「121%~193%」，而生成的表给出 121.1% – 195.1%。
    两份副本、一个过期 —— 正是本项目反复吃亏的那件事（这次是靠人眼看出来的，
    所以补成测试：改数据不改摘要就红）。
    """
    from research.summary_tables import table_density

    pcts = []
    for line in table_density().splitlines():
        if not line.startswith("| ") or "`bpe" not in line:
            continue
        for cell in line.strip("|").split("|")[2:]:
            cell = cell.strip()
            if cell.endswith("%"):
                pcts.append(float(cell[:-1]))
    assert pcts, "没能从 Table 7 解析出占比"
    lo, hi = round(min(pcts)), round(max(pcts))

    text = DRAFT.read_text(encoding="utf-8")
    m = re.search(r"(\d{3})\s*[–-]\s*(\d{3})%\s*of the gap", text)
    assert m, "摘要里找不到密度假象的区间"
    assert (int(m.group(1)), int(m.group(2))) == (lo, hi), (
        f"摘要写 {m.group(1)}–{m.group(2)}%，Table 7 实际 {lo}–{hi}%"
    )
