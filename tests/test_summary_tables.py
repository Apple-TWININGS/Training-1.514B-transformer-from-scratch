"""``research/summary_tables.py`` 的守卫。

论文的每张表都由那个模块生成，所以它的错误会**直接进投稿版**，
而且不会有任何其它测试发现 —— 表还在，只是数字错了。

五条最危险的失效模式，各一条测试（第 1–4 条都**真的发生过**）：

1. **静默的 nan**：把没有 ``probe_curve`` 的臂并进匹配 BPB 的表，
   整张表会变成破折号并安静地生成成功。
2. **epochs 写反**：``tokens/budget`` 与 ``budget/tokens`` 差一个数量级，
   而且反着写会把本节要讲的混淆项的**方向**搞反。
3. **引用错臂**：同一个语料有多个臂，ρ 从哪个臂出必须确定 ——
   实测踩过：把一个 1 seed/变体的标定臂当成主结果写进了 README。
4. **表号撞车 / 乱序**：渲染顺序必须**正好**是 1..N。实测事故：两个并行改动各自加表，
   一个用 18（撞 notes 探针）、一个用 19（撞生成侧面板），重生成 ``paper/tables.md``
   会写出**两份 18 与两份 19**；而 ``main()`` 当时还渲染成
   ``…13, 15, 14, 16, 20, 21, 17…`` —— 编号集合全对，块顺序是乱的。
5. **产物陈旧**：``paper/tables.md`` 与生成器不同步时，表还在、编号还对、
   数字却是上一版的。改生成器而忘了重生成，没有任何东西会说话。
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research import summary_tables as ST  # noqa: E402
from research.pilot_analysis import load_groups, rho_table  # noqa: E402

RESULTS = PROJECT / "research" / "results"


def _has_curve(name: str) -> bool:
    row = next(iter(load_groups(RESULTS / f"{name}.jsonl").values()))[0]
    return len(row.get("probe_curve") or []) > 0


def test_curve_arms_actually_have_probe_curves():
    """匹配 BPB 的表只能用**真的有 probe_curve** 的臂。

    实测：``pilot-s`` 的 probe_curve 长度是 0（沿途每点测探针是 pilot-s2 才加的），
    把它并进 curve 会让 ``common_bpb_range`` 返回 nan —— 而那是**静默**的：
    表照常生成，只是所有数字变成「—」。
    """
    for corpus, spec in ST.ARMS.items():
        for arm in spec["curve"]:
            assert _has_curve(arm), (
                f"{corpus} 的 curve 臂 {arm} 没有 probe_curve —— "
                f"它会让匹配 BPB 的表静默变成一堆破折号"
            )
        for arm in spec["main"]:
            assert _has_curve(arm) or arm == "pilot-s", (
                f"{corpus} 的 main 臂 {arm} 意外地没有 probe_curve"
            )


def test_no_table_silently_degrades_to_dashes():
    """生成的表里不该出现**裸破折号单元格** —— 那是静默 nan 的指纹。

    ⚠️ Table 1（语料）**豁免**：wiki-330m 的文档数确实没有记录，
    那个破折不表示 nan，而是「这个量不存在」。除此之外的破折号
    都意味着某个上游函数返回了 nan 而没人发现。
    """
    bad = []
    for fn in (ST.table_granularity, ST.table_bpb, ST.table_bpb_pairs,
               ST.table_conventions, ST.table_matched, ST.table_density,
               ST.table_null, ST.table_window_variance, ST.table_separability,
               ST.table_budget, ST.table_baselines):
        for line in fn().splitlines():
            if not line.startswith("|") or set(line) <= set("|-: "):
                continue          # 表头分隔行
            for cell in line.strip("|").split("|"):
                if cell.strip() == "—":
                    bad.append(f"{fn.__name__}: {line.strip()[:70]}")
    assert not bad, "表里出现裸破折号（上游返回了 nan）：\n  " + "\n  ".join(bad)


def test_epochs_are_budget_over_corpus_tokens():
    """epochs = 预算 ÷ 语料 token 数。写反会把混淆项的方向搞反。

    实测：byte 的语料有 840,308,359 token，2B 预算 → **2.38** 个 epoch。
    写成 840M/2B 会得到 0.42，从而得出「最细的分词器 epoch 最多」——
    而事实恰好相反（byte 2.38 vs bpe-32000 9.50），那正是本项目
    protocol rule 3 要讲的那个反向混淆项。
    """
    text = ST.table_granularity()
    row = next(l for l in text.splitlines() if l.startswith("| `byte`"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[-1] == "2.38", f"byte 的 epochs 应为 2.38，实得 {cells[-1]}"
    row = next(l for l in text.splitlines() if l.startswith("| `bpe-32000`"))
    assert [c.strip() for c in row.strip("|").split("|")][-1] == "9.50"


def test_conventions_table_comes_from_the_main_arm():
    """Table 5 的 ρ 必须与**主臂**的 ``rho_table`` 逐位相同。

    实测踩过：一个 1 seed/变体的标定臂（`pilot-nullcal`）的 ρ 被当成主结果
    写进了 README，而它与 9 run 主臂的值不同 —— 其中 `rare_bound` 的
    归一化 ρ **符号相反**（−0.029 vs +0.029）。数字全是真的，臂是错的。
    """
    g = ST._merge(ST.ARMS["wiki-330m"]["main"])
    want = {}
    for r in rho_table(g):
        if not r.get("missing"):
            want[r["label"]] = tuple(round(r["modes"][m]["all"], 3)
                                     for m in ("raw", "adjusted", "normalized"))

    # ⚠️ 只解析 wiki 那一段：两个语料的表格行标签文字**完全相同**，
    #    不限定范围的话后写的 md-mix 会覆盖 wiki，测试就永远看着 md-mix 的答案。
    text = ST.table_conventions()
    start = text.index("**wiki-330m**")
    end = text.index("**md-mix**", start)
    got = {}
    for line in text[start:end].splitlines():
        if not line.startswith("| ") or "ρ" in line or "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 4 and cells[0] in want:
            try:
                got[cells[0]] = tuple(round(float(c), 3) for c in cells[1:])
            except ValueError:
                continue
    assert got, "没能从 Table 5 的 wiki 段里解析出任何数据行"
    assert len(got) == len(want), f"解析到 {len(got)} 行，主臂有 {len(want)} 行"
    for k, v in got.items():
        assert v == want[k], f"{k}：表里 {v}，主臂实际 {want[k]}"


def test_density_share_is_an_absolute_ratio():
    """假象占比用**绝对值之比** —— 带符号会让 char 那行变成负数。

    「假象占比为负」没有意义：假象的**幅度**不可能小于 0，
    只是它的方向可能与真实差相反（char 就是这种）。
    """
    text = ST.table_density()
    for line in text.splitlines():
        if line.startswith("| wiki-330m | `") or line.startswith("| md-mix | `"):
            for cell in line.strip("|").split("|")[2:]:
                pct = cell.strip()
                if pct.endswith("%"):
                    assert not pct.startswith("-"), f"占比出现负值：{line}"


# ---------------------------------------------------------------------------
# L 档：规模不同，**不能**和 S 档并进同一个均值
# ---------------------------------------------------------------------------
def _l_workspace(tmp_path: pathlib.Path, keep: int | None = None) -> pathlib.Path:
    """造一个只含 wiki S 臂 + 一个假 `pilot-l.jsonl` 的结果目录。

    为什么要复制真实的 S 臂而不用手写的假行：Table 12 要拿 L 档的 BPB 和
    **S 主臂**并列，而手写的行一旦字段不全（缺 `probe_bpb`、缺 `probe_gaps`），
    测试会在无关的地方因为 KeyError 失败，看起来像被测代码坏了。
    复制真实结果则连字段形状都一起验了。

    ``keep`` 只保留前 N 行 —— 用来模拟「L 档跑到一半」。
    """
    res = tmp_path / "results"
    res.mkdir(exist_ok=True)
    # ⚠️ 臂清单**从生成器读**，不要在这里再抄一份。抄一份的话，往主臂里加一条新臂
    #    （例如种子加固臂 pilot-s4）时这里不会跟着变，于是表里多出一个变体、
    #    而测试仍然全绿 —— 本项目在「同一件事的第二份副本」上栽过多次。
    for arm in ST.ARMS["wiki-330m"]["main"]:
        (res / f"{arm}.jsonl").write_bytes((RESULTS / f"{arm}.jsonl").read_bytes())
    lines = (RESULTS / "pilot-s2.jsonl").read_text(encoding="utf-8").splitlines()
    if keep is not None:
        lines = lines[:keep]
    else:
        # ⚠️ L 档的完整判据现在是 **30 run**（6 变体 × 5 seed），而 `pilot-s2`
        #    只有 3 seed/变体：直接拿它当假 L 臂会被 `_incomplete_note` 读成
        #    「18/30 未跑完」。**复制**这些行（`run_id` 换新、seed 移位）凑到每变体 6 行 ——
        #    每变体均值逐位不变，所以 Δ 与两个 ρ 都不动，只是 n 够大不再报警。
        dup = []
        for i, line in enumerate(lines):
            r = json.loads(line)
            r["run_id"] = f"{r['run_id']}-dup{i}"
            r["seed"] = int(r.get("seed", 0)) + 10
            dup.append(json.dumps(r, ensure_ascii=False))
        lines = lines + dup
    (res / "pilot-l.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def test_l_tier_is_a_separate_scale(monkeypatch, tmp_path):
    """`pilot-l` **不许**出现在任何 `main` / `curve` 列表里。

    实测过的坑是「同一个量存在多份含义不同的副本」（本项目反复栽在这上面）。
    把 S 档（10.6M 非嵌入参数 / 164M token）与 L 档（85.1M / 2.0B）并进
    同一个 `main`，得到的「BPB 均值」两个规模都不属于 —— 而表里完全看不出来：
    数字还是数字，排序还是排序，误差棒也正常。
    """
    for corpus, spec in ST.ARMS.items():
        for key in ("main", "curve"):
            assert ST.L_ARM not in spec[key], (
                f"{corpus} 的 {key} 里混进了 {ST.L_ARM} —— 跨规模的均值不可解释"
            )
    assert ST.L_ARM == "pilot-l"
    # ⚠️ 判据随臂走：L 档现在是 `pilot-l` + `pilot-l-s2` 合并（seed 0–4），
    #    6 × 5 = 30。仍写 18 的话，「只读主臂」会静默通过这条守卫 ——
    #    而只读主臂给出的判词是 3/15，与加固后的 0/15 相反。
    assert ST.L_ARMS == ("pilot-l", "pilot-l-s2"), "L 档两个臂的清单变了"
    assert ST.L_EXPECTED_ROWS == 30, "6 个分词器 × 5 seed，改了就要同时改判据"


def test_l_tier_warns_loudly_when_incomplete(monkeypatch, tmp_path):
    """跑了一半的 L 档必须**自己**在表里说明 —— 它和跑完的表长得一模一样。

    排序完整、误差棒正常、没有任何可疑之处；读的人没有任何线索去怀疑它。
    所以「未完成」只能由生成器写出来。
    """
    monkeypatch.setattr(ST, "RESULTS", _l_workspace(tmp_path, keep=5))
    text = ST.table_l_tier()
    assert "未跑完" in text, "半成品表没有任何警告"
    assert "5/30" in text, f"没报出正确的进度：\n{text[:600]}"


def test_l_tier_delta_is_l_minus_s(monkeypatch, tmp_path):
    """Δ 列必须是 **L 均值 − S 均值**，两边都得来自各自的臂。

    这类错误不会被任何东西发现：Δ 抄成 S−L 会**整体变号**，
    而「L 比 S 差多少」与「S 比 L 差多少」在表里都说得通。
    """
    res = _l_workspace(tmp_path)
    monkeypatch.setattr(ST, "RESULTS", res)

    l_groups = load_groups(res / "pilot-l.jsonl")
    s_groups: dict = {}
    for arm in ST.ARMS["wiki-330m"]["main"]:
        for v, rows in load_groups(res / f"{arm}.jsonl").items():
            s_groups.setdefault(v, []).extend(rows)
    from research.pilot_analysis import variant_mean

    lm, sm = variant_mean(l_groups, "val_bpb"), variant_mean(s_groups, "val_bpb")

    text = ST.table_l_tier()
    assert "未跑完" not in text, "完整数据不该被判为半成品"
    assert "identical order" in text

    row = next(l for l in text.splitlines() if l.startswith("| ") and "`byte`" in l)
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert abs(float(cells[4]) - (lm["byte"] - sm["byte"])) < 5e-5, (
        f"Δ 列 {cells[4]} ≠ L−S {lm['byte'] - sm['byte']:.4f}"
    )
    assert abs(float(cells[2].split("±")[0]) - lm["byte"]) < 5e-5
    assert abs(float(cells[3].split("±")[0]) - sm["byte"]) < 5e-5


def test_l_conventions_reads_the_l_arm(monkeypatch, tmp_path):
    """Table 13 的 ρ 必须来自 **L 臂**，不能顺手用 S 主臂。

    实测踩过同类错误：一个 1 seed/变体的标定臂的 ρ 被当成主结果写进了 README
    —— 数字全是真的，臂是错的，而没有任何测试会发现。
    这里让「L 臂」等于 `pilot-s2`（于是它和 S 主臂**必然不同**），
    再要求表里的值与 L 臂逐位一致。
    """
    res = _l_workspace(tmp_path)
    monkeypatch.setattr(ST, "RESULTS", res)
    want = {r["label"]: r["modes"]["raw"]["all"]
            for r in rho_table(load_groups(res / "pilot-l.jsonl"))
            if not r.get("missing")}

    text = ST.table_l_conventions()
    got = {}
    for line in text.splitlines():
        if not line.startswith("| ") or "ρ" in line or "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 4 and cells[0] in want:
            got[cells[0]] = float(cells[1])
    assert got, "Table 13 里没有解析到数据行"
    for k, v in got.items():
        assert abs(v - want[k]) < 5e-4, f"{k}：表里 {v}，L 臂实际 {want[k]}"


# ---------------------------------------------------------------------------
# ⚠️ 表号：渲染出的编号必须**按 1..N 递增**，不只是「互不相同」
# ---------------------------------------------------------------------------
def rendered_tables() -> list[tuple[str, int]]:
    """按**渲染顺序**返回 ``[(函数名, 表号), ...]``。

    ⚠️ 顺序取自 ``ST.TABLE_RENDERERS`` —— 那正是 ``main()`` 用来渲染的同一份清单，
    所以这里比的是**真实产物**里的块顺序，而不是测试自己重排出来的另一份。

    ⚠️ 编号只能从**渲染结果**里读，不能从函数名、docstring 或函数定义位置里读：
    实测那次事故里三个地方各写各的号，函数名里根本没有编号。
    """
    out: list[tuple[str, int]] = []
    for fn in ST.TABLE_RENDERERS:
        m = re.match(r"## Table (\d+)", fn())
        assert m, f"`{fn.__name__}` 的渲染结果没有 `## Table N` 表头 —— 取不到编号"
        out.append((fn.__name__, int(m.group(1))))
    return out


def _assert_table_numbers_are_strictly_increasing(pairs: list[tuple[str, int]]) -> None:
    """判据本体：渲染顺序必须**正好**是 1, 2, ..., N。测试与自证测试共用它。

    为什么不是「互不相同 + 无缺号」：那样只比 ``set``，**顺序可以任意错乱而无人发现** ——
    实测 ``main()`` 渲染成 ``…13, 15, 14, 16, 20, 21, 17, 18, 19``，编号集合完全正确，
    产物里的块却是乱序的；论文读者按编号找表会先撞见 15。
    """
    nums = [n for _, n in pairs]
    assert nums, "一个表都没渲染出来"
    dupes = sorted({n for n in nums if nums.count(n) > 1})
    if dupes:
        where = "; ".join(
            f"Table {n} ← " + ", ".join(fn for fn, k in pairs if k == n) for n in dupes)
        raise AssertionError(
            f"两张表共用一个表号（重生成 paper/tables.md 会写出重复编号）：{where}")
    want = list(range(1, len(nums) + 1))
    if nums != want:
        i = next(k for k, (a, b) in enumerate(zip(nums, want)) if a != b)
        raise AssertionError(
            f"渲染顺序不是 1..{len(nums)}（表号集合可能完全正确，但**块顺序**是乱的）：\n"
            f"  实际：{nums}\n  应为：{want}\n"
            f"  首个错位在第 {i + 1} 块：渲染的是 Table {nums[i]}（`{pairs[i][0]}`），"
            f"应为 Table {want[i]}。")


def test_rendered_table_numbers_are_strictly_increasing():
    """渲染出的表号必须**按 1..N 递增**，而不只是「互不相同、无缺号」。

    实测事故（并发改动造成的编号冲突）：一个改动给 K-12 混排域的两张表写了
    18 / 19，而 18 已被 notes 探针、19 已被生成侧面板占用 —— 于是
    ``python -m research.summary_tables --out paper/tables.md`` 会写出
    **两份 Table 18 与两份 Table 19**，编号还一路进正文引用。

    ⚠️ 只查重复/缺号挡不住第二种事故：那时 ``main()`` 渲染成
    ``…13, 15, 14, 16, 20, 21, 17, 18, 19``，集合检查一路全绿，产物却是乱序的 ——
    「唯一且连续」正是它存活下来的原因。

    ⚠️ ``tests/test_draft_claims.py::test_no_dangling_table_references`` 挡不住它：
    那边把编号收进一个 ``set``，重复的号在集合里**自动消失**，只剩「引用存在」。
    """
    _assert_table_numbers_are_strictly_increasing(rendered_tables())


def test_every_renderer_is_wired_into_the_render_order():
    """模块里的每个 ``table_*`` 渲染器都必须进 ``TABLE_RENDERERS``。

    ⚠️ 漏挂的渲染器**不会报错**：函数写好了、有表号、上面那条守卫也看不见它，
    而 ``main()`` 从不调用它 —— 论文里那张表凭空消失，所有测试还是绿的。
    """
    wired = {fn.__name__ for fn in ST.TABLE_RENDERERS}
    defined = {n for n in dir(ST)
               if n.startswith("table_") and callable(getattr(ST, n))}
    assert not (defined - wired), (
        f"这些渲染器没有进 TABLE_RENDERERS（渲染不到论文里）：{sorted(defined - wired)}")
    assert not (wired - defined), f"TABLE_RENDERERS 里有不存在的函数：{sorted(wired - defined)}"


def test_the_table_number_guard_actually_fires(monkeypatch):
    """自证判据会红：**同号**与**乱序**两种都要报出来。

    一条永远绿的守卫等于没有守卫。同号那半沿用旧事故的形状：让 20 号被两个函数共用；
    乱序那半是本轮新加严的部分 —— 把 14 / 15 两块对调，编号集合仍然完全正确，
    只有顺序检查能发现它。
    ⚠️ 两块按**函数名**找，不按下标写死 —— 下标会在将来插表时静默指错一对。
    """
    names = [fn.__name__ for fn in ST.TABLE_RENDERERS]
    swapped = list(ST.TABLE_RENDERERS)
    i, j = names.index("table_baselines"), names.index("table_l_window_correction")
    swapped[i], swapped[j] = swapped[j], swapped[i]         # 14 与 15 对调，编号仍唯一
    monkeypatch.setattr(ST, "TABLE_RENDERERS", tuple(swapped))
    with pytest.raises(AssertionError, match="渲染顺序不是 1"):
        _assert_table_numbers_are_strictly_increasing(rendered_tables())

    dup = list(ST.TABLE_RENDERERS)
    dup[names.index("table_notes_probe")] = ST.table_k12_fertility   # 于是 20 号出现两次
    monkeypatch.setattr(ST, "TABLE_RENDERERS", tuple(dup))
    with pytest.raises(AssertionError, match="共用一个表号"):
        _assert_table_numbers_are_strictly_increasing(rendered_tables())


# ---------------------------------------------------------------------------
# ⚠️ 产物：`paper/tables.md` 必须与生成器同步，否则它会**静默陈旧**
# ---------------------------------------------------------------------------
TABLES_MD = PROJECT / "paper" / "tables.md"


def _normalize_newlines(text: str) -> str:
    """把 CRLF 折成 LF —— 比对前两边都要过一遍。

    ⚠️ 生成器用 ``Path.write_text`` 写入，在 Windows 上落盘是 **CRLF**
    （实测 723 个 CRLF、0 个裸 LF），而 ``.gitattributes`` 是
    ``* text=auto eol=lf``：git 在 add 时归一成 LF，别人 clone 出来的工作区
    又是 LF。不做归一化的话，这条测试在「刚重生成过的本机」和「刚 clone 的 CI」
    上结果相反，而且两种情况下报的都是「产物陈旧」—— 与真实原因无关。
    """
    return text.replace("\r\n", "\n")


def _first_differences(fresh: str, committed: str, limit: int = 5) -> list[str]:
    """返回前 ``limit`` 处差异的说明（行号 + 两边各是什么），无差异则为空列表。"""
    a = _normalize_newlines(fresh).splitlines()
    b = _normalize_newlines(committed).splitlines()
    out: list[str] = []
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<没有这一行>"
        y = b[i] if i < len(b) else "<没有这一行>"
        if x != y:
            out.append(f"第 {i + 1} 行：生成器 {x[:90]!r} ≠ 已提交 {y[:90]!r}")
            if len(out) >= limit:
                break
    return out


def _assert_tables_md_is_fresh(fresh: str, committed: str) -> None:
    """判据本体：重生成的文本与已提交的 ``paper/tables.md`` 必须逐字节相同。

    测试与自证测试共用它；``fresh`` / ``committed`` 都先做换行归一化再比。
    """
    assert fresh.strip(), "生成器什么都没输出 —— 先查它是不是报错了"
    if _normalize_newlines(fresh) == _normalize_newlines(committed):
        return
    raise AssertionError(
        "paper/tables.md 与生成器不同步（改了生成器却没重生成，产物会**静默陈旧**："
        "表还在、编号还对、数字是上一版的）：\n  "
        + "\n  ".join(_first_differences(fresh, committed))
        + "\n  修法：.venv\\Scripts\\python.exe -m research.summary_tables --out paper/tables.md")


def test_committed_tables_md_is_not_stale(tmp_path):
    """``paper/tables.md`` 必须与生成器**逐字节**同步。

    为什么必须单独有一条：上面那条表号守卫只管编号，产物与生成器是否同步它一概不管。
    改了生成器（换臂、改口径、加一行说明）而忘了重生成，``paper/tables.md``
    就**静默陈旧** —— 而这正是本次事故的成因之一。

    ⚠️ 代价：实测**一次约 12 秒**（模块导入约 9 秒、21 张表现算约 1 秒；
    空闲时 11.9 s，与另一份全量测试并发时 15.8 s）。跑的是**仓库既有 CLI**
    而不是把 21 个函数在原地重算一遍的第二份实现 —— 两份实现的话，
    拼接方式（``"\\n---\\n\\n".join``）会各写各的，而这里恰恰要连拼接一起验。
    """
    out = tmp_path / "tables.md"
    proc = subprocess.run(
        [sys.executable, "-m", "research.summary_tables", "--out", str(out)],
        cwd=PROJECT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=600,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert proc.returncode == 0, f"生成器退出码 {proc.returncode}：{proc.stderr[-2000:]}"
    assert out.is_file(), f"生成器没写出文件：{proc.stdout[-500:]}"
    _assert_tables_md_is_fresh(out.read_text(encoding="utf-8"),
                               TABLES_MD.read_text(encoding="utf-8"))


def test_the_staleness_guard_actually_fires():
    """自证这条守卫会红，且**换行不算差异**。

    前半：往「已提交」那一份里插一行，判据必须报出「不同步」并指出行号。
    后半：把同一份文本在 LF ↔ CRLF 之间来回换，判据必须仍然绿 ——
    ⚠️ 少了这一半，一个忘掉归一化的写法会永远红，而被当成「产物又陈旧了」重生成
    无数次，真正的问题（测试写错了）没人会去看。
    """
    fresh = TABLES_MD.read_text(encoding="utf-8")
    mutated = fresh.replace("## Table 2", "## Table 2（有人手改过）", 1)
    assert mutated != fresh, "没插进去 —— 这条自证失效了"
    with pytest.raises(AssertionError, match="不同步"):
        _assert_tables_md_is_fresh(fresh, mutated)

    lf = _normalize_newlines(fresh)
    _assert_tables_md_is_fresh(lf, lf.replace("\n", "\r\n"))
    _assert_tables_md_is_fresh(fresh, fresh)

