"""汉字分解表（Unihan 部首 + 残余笔画）：子字符 tokenization 基线要用的唯一外部数据。

为什么用 Unihan，而不是 Si et al. 2023 用的那套 IDS 表
--------------------------------------------------------
子字符 tokenization（Si et al., TACL 2023）按**字形**把汉字拆成部件序列。要复现它
需要一张形近分解（IDS: Ideographic Description Sequence）表，而主流那张表（CJKVI-IDS、
CHISE）的许可条款不允许我们直接再发布 —— 本项目的规矩是：**主语料只要求
obtainable，能进仓库的东西才要求 redistributable**（见 `data/sources.py` 的说明）。

Unihan 由 Unicode 联盟发布（Unicode License v3），**可以再发布**，且提供
``kRSUnicode``（部首序号 + 残余笔画数）与 ``kTotalStrokes``：

    汉   kRSUnicode 85.2   → 部首 85（氵）+ 残余 2 画
    湖   kRSUnicode 85.9

这是**同一思路的粗粒度版本**：只给两层（部首、笔画），不给递归的部件树。写论文时
必须如实说明这个差别，不能声称复现了 Si et al. 的分解粒度。

⚠️ 一个绕不过去的性质：分解**不可逆**
--------------------------------------
「部首 85 + 残余 2 画」对应的汉字不止一个（汪、汊…），所以「把字符拆成部件」这条
路**天然不是单射**：拿回一串部件，拼不回原来的字。这对本项目的协议是硬约束 ——
`data/pipeline.py` 的往返校验（`decode(encode(x)) == x`）与 BPB 的分母都要求编码可逆。

于是子字符臂的编码规则必须是**可逆**的，具体规则见 `data/tokenizers.py` 的
``_build_subchar``：唯一可辨识的 (部首, 残余) 直接用部件；**有歧义的字额外带一个
「字本身」单元**。代价是那些字更长，好处是分解仍然是分解（模型仍要学着从部件
组出字来），而且往返、字节守恒、BPB 全部成立。这个取舍本身就是可测的：歧义比例
直接报出来。
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys
import urllib.request
import zipfile
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

UNIHAN_URL = "https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip"
CACHE_DIR = PROJECT / "data_cache" / "unihan"
RS_MEMBER = "Unihan_RadicalStrokeCounts.txt"
IRG_MEMBER = "Unihan_IRGSources.txt"

#: 到哪个成员里找 ``kRSUnicode`` / ``kTotalStrokes``。
#:
#: ⚠️ 顺序不能反。Unicode 15.1 的 Unihan 重组把这两个字段从
#: ``Unihan_RadicalStrokeCounts.txt`` **搬到了** ``Unihan_IRGSources.txt`` ——
#: 而那个旧文件名听起来才像是该放它们的地方。照着文件名猜的结果是：解析到
#: **0 个字**，而脚本**不报错**（它只是"没找到"）。实测踩过一次（Unicode 18.0）。
#: 所以两个成员都读，并把「实际从哪个成员读到」打印出来；一个都没有时给出
#: 明确诊断（列出 zip 里有什么、以及每个成员里有哪些字段）。
RS_MEMBERS = (IRG_MEMBER, RS_MEMBER)

#: 派生表的默认落盘位置。**它是可提交的**：只包含我们语料里出现过的字，
#: 约几百 KB，且 Unihan 数据允许再发布（附许可声明即可，见文件头）。
DEFAULT_TABLE = HERE / "decomposition-rs.tsv"

LICENSE_NOTICE = (
    "# 派生自 Unicode Unihan 数据库（kRSUnicode / kTotalStrokes）。\n"
    "# 版权与许可：Unicode® Data Files，见 https://www.unicode.org/license.txt\n"
    "# 本文件是可再发布的派生数据；再发布时请保留本声明。\n"
)


def fetch(cache_dir: pathlib.Path = CACHE_DIR, timeout: int = 120) -> pathlib.Path:
    """下载 Unihan.zip（约 8 MB），已存在就复用。

    不校验固定字节数：URL 指向 ``latest``，UCD 每个版本都会让大小变一点点，
    写死大小会让脚本在某次 Unicode 更新后**永久失效**。改为校验它是合法 zip
    且含有我们需要的那张表 —— 那才是真正的前提。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "Unihan.zip"
    if not dest.is_file():
        print(f"[decomposition] 下载 {UNIHAN_URL} …", flush=True)
        with urllib.request.urlopen(UNIHAN_URL, timeout=timeout) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"[decomposition] {len(data):,} B → {dest}")
    return dest


def parse_rs(lines) -> dict[str, tuple[int, int, int | None]]:
    """解析 ``Unihan_RadicalStrokeCounts.txt`` → ``{char: (部首, 残余笔画, 总笔画)}``。

    格式（UAX #38）::

        U+6C49\tkRSUnicode\t85.2
        U+6F6E\tkRSUnicode\t85.8 85.8'      ← 可能多个值（简/繁差异），取第一个
        U+6C49\tkTotalStrokes\t5 5          ← 也可能两个值

    ⚠️ 带撇号的值（``120.4'``）表示该笔画的**简化变体**。这里按原样取数字部分：
    它仍然是一个合法的（部首, 残余笔画）对，而我们只需要一个确定性的划分。
    """
    rs: dict[str, tuple[int, int]] = {}
    totals: dict[str, int] = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        cp, field, value = parts[0], parts[1], parts[2].strip()
        if not cp.startswith("U+"):
            continue
        char = chr(int(cp[2:], 16))
        first = value.split()[0].rstrip("'")
        if field == "kRSUnicode":
            try:
                rad, residual = first.split(".", 1)
                rs[char] = (int(rad), int(residual))
            except ValueError:
                continue
        elif field == "kTotalStrokes":
            try:
                totals[char] = int(first)
            except ValueError:
                continue
    out: dict[str, tuple[int, int, int | None]] = {}
    for char, (rad, residual) in rs.items():
        out[char] = (rad, residual, totals.get(char))
    return out


def _fields_of(lines) -> dict[str, int]:
    """每个成员里出现了哪些字段（用于「找不到」时的可读诊断）。"""
    from collections import Counter

    counts: Counter[str] = Counter()
    for raw in lines:
        if raw.startswith("#") or not raw.strip():
            continue
        parts = raw.split("\t")
        if len(parts) >= 2:
            counts[parts[1]] += 1
    return dict(counts)


def read_unihan(zip_path: pathlib.Path, verbose: bool = True):
    """从 zip 里读分解表（内存解析，不解包到磁盘）。

    返回 ``(表, 来源成员名)``。两个候选成员都读，取第一个真有数据的 —— 见
    :data:`RS_MEMBERS` 的说明（Unicode 15.1 重组把字段搬过家）。
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for member in RS_MEMBERS:
            if member not in names:
                continue
            with zf.open(member) as fh:
                lines = io.TextIOWrapper(fh, encoding="utf-8").read().splitlines()
            table = parse_rs(lines)
            if table:
                if verbose:
                    print(f"[decomposition] 从 {member} 读到 {len(table):,} 个字")
                return table, member
        # 一个都没读到：把「有什么」列出来，而不是让调用方对着空字典猜
        detail = []
        for member in sorted(names):
            with zf.open(member) as fh:
                head = io.TextIOWrapper(fh, encoding="utf-8").read().splitlines()
            detail.append(f"    {member}: {_fields_of(head)}")
        raise ValueError(
            f"{zip_path} 里没有任何成员含 kRSUnicode/kTotalStrokes。\n"
            f"  找过的成员：{list(RS_MEMBERS)}\n"
            f"  实际内容与字段：\n" + "\n".join(detail)
        )


def load(path: pathlib.Path = DEFAULT_TABLE) -> dict[str, tuple[int, int, int | None]]:
    """读派生表。缺文件时报出**怎么生成**，而不是让调用方猜。"""
    if not path.is_file():
        raise FileNotFoundError(
            f"没有分解表 {path}。生成：\n"
            f"  python -m data.decomposition build --corpus corpus/wiki-330m"
        )
    out: dict[str, tuple[int, int, int | None]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        cells = raw.split("\t")
        if len(cells) < 3 or cells[0] == "char":
            continue
        total = int(cells[3]) if len(cells) > 3 and cells[3] not in ("", "-") else None
        out[cells[0]] = (int(cells[1]), int(cells[2]), total)
    return out


def corpus_chars(corpus: pathlib.Path, limit_bytes: int = 60_000_000) -> set[str]:
    """语料里出现过的字（读原始分片，只读前若干字节就够覆盖常用字）。"""
    files = sorted((corpus / "raw").glob("*.txt")) if corpus.is_dir() else [corpus]
    seen: set[str] = set()
    budget = limit_bytes
    for f in files:
        if budget <= 0:
            break
        with f.open("r", encoding="utf-8", errors="ignore") as fh:
            chunk = fh.read(min(budget, 8_000_000))
        budget -= len(chunk.encode("utf-8"))
        seen.update(chunk)
    return seen


def write_table(rs: dict, chars: set[str], out: pathlib.Path) -> dict:
    """把分解写成派生表，并返回统计（覆盖率与歧义率）。"""
    rows = []
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for c in chars:
        if c in rs:
            rad, residual, total = rs[c]
            groups[(rad, residual)].append(c)
            rows.append((c, rad, residual, total))
    rows.sort(key=lambda r: r[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(LICENSE_NOTICE)
        fh.write("char\tradical\tresidual_strokes\ttotal_strokes\n")
        for c, rad, residual, total in rows:
            fh.write(f"{c}\t{rad}\t{residual}\t{total if total is not None else '-'}\n")
    ambiguous = sum(len(v) for v in groups.values() if len(v) > 1)
    return {
        "chars_in_corpus": len(chars),
        "chars_with_rs": len(rows),
        "coverage": len(rows) / max(1, len(chars)),
        "distinct_rs_pairs": len(groups),
        "chars_in_ambiguous_pairs": ambiguous,
        "ambiguity_share": ambiguous / max(1, len(rows)),
    }


# ---------------------------------------------------------------------------
# 真·分解：IDS（cjk-decomp）
# ---------------------------------------------------------------------------
# Unihan 的 (部首, 残余笔画) 是**分类**，不是分解（见模块 docstring 的实测），
# 所以子字符臂必须用真正的字形分解表。这里用 amake/cjk-decomp：
#
#   * **Apache-2.0**，可再发布（附声明即可）；Unihan 的替代品里它是最干净的。
#   * 内容是**递归 IDS**：``汉`` → ``a(氵,又)``（⿰ 左右）、``学`` → ``d(…,子)``（⿱ 上下）。
#     这正是 Si et al. 2023 那类子字符分解的同类数据。
#   * 用 **sha256 钉住**而不是「钉 URL 的 master 分支」：分支上的文件会变，
#     而实验必须可复现。哈希不符就报错，不静默用新版本。
IDS_URL = ("https://raw.githubusercontent.com/amake/cjk-decomp/master/cjk-decomp.txt")
IDS_SHA256 = "5accf5661dd509d4bc5966afaeb7f763231a39f23b00acda89d6c040740b8ab6"
IDS_SIZE = 1_422_452
IDS_CACHE = PROJECT / "data_cache" / "cjk-decomp"
DEFAULT_IDS_TABLE = HERE / "decomposition-ids.tsv"

#: IDS 表达式里的**运算符**（UAX #45 / cjk-decomp 的记法）。
#: a=⿰左右 d=⿱上下 l=⿲ 左中右 …；``ra/rd/me/msp/ctl/…`` 是笔画级描述。
IDS_OPS = ("a", "d", "l", "r", "o", "w", "s", "p", "sp", "me", "msp", "ra", "rd",
           "ctl/t", "ctl/b", "ctl/l", "ctl/r", "t", "b", "ee", "yu")


def fetch_ids(cache_dir: pathlib.Path = IDS_CACHE, timeout: int = 120) -> pathlib.Path:
    """下载并**校验哈希**的 IDS 表。"""
    import hashlib

    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "cjk-decomp.txt"
    if dest.is_file():
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got == IDS_SHA256:
            return dest
        print(f"[decomposition] 本地缓存哈希不符（{got[:12]}…），重新下载")
    print(f"[decomposition] 下载 {IDS_URL} …", flush=True)
    with urllib.request.urlopen(IDS_URL, timeout=timeout) as resp:
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != IDS_SHA256:
        raise ValueError(
            f"IDS 表哈希不符：期望 {IDS_SHA256[:16]}…，实际 {got[:16]}…（{len(data):,} B）\n"
            f"  这张表决定了子字符臂的分解结果，静默接受一个新版本等于让实验不可复现。\n"
            f"  若确实要升级：改 data/decomposition.py 里的 IDS_SHA256，并在提交信息里说明原因。"
        )
    dest.write_bytes(data)
    print(f"[decomposition] {len(data):,} B（哈希校验通过）→ {dest}")
    return dest


def split_components(expr: str) -> list[str]:
    """把一层 IDS 表达式拆成顶层部件。

    ``a(氵,又)`` → ``['氵', '又']``；``d(37044,子)`` → ``['37044', '子']``；
    没有括号的（``me(㇐)`` 之类已剥壳后只剩一个）原样返回一个元素。

    ⚠️ 必须**按括号深度**切分，不能直接 ``split(",")``：嵌套表达式里也有逗号
    （例如三部件字的中间层），图省事会让部件被切碎，而结果看起来仍然「有分解」。
    """
    if "(" not in expr or not expr.rstrip().endswith(")"):
        return [expr.strip()] if expr.strip() else []
    inner = expr[expr.index("(") + 1:expr.rindex(")")]
    parts: list[str] = []
    depth = 0
    cur = ""
    for ch in inner:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _safe_chr(cp: int) -> str:
    """码点 → 字符，**拒绝代理区**（U+D800–U+DFFF）。

⚠️ 上游表里有落在代理区的码点（实测：某个 IDS 组件被写成代理区的十进制码点），
    而 ``chr()`` 会照单全收生成一个**孤立代理字符** —— 于是写文件时在
    ``UnicodeEncodeError: surrogates not allowed`` 上崩掉，而且崩在「写表」这一步，
    看起来像文件系统的问题。
    这里把它降级成一个**可见的标记** ``<cp>``：分解结果里多一个怪单元，
    但不会静默丢字、也不会把整张表搞崩。

    （顺带记一个自作自受的坑：这段注释的第一版把那个码点**逐字**写成 Python
    的转义序列，于是文档字符串自己解析出一个孤立代理字符 —— **模块在 import 时
    就崩**，而报错指着 position 76 这种与病因无关的位置。别把转义序列原样写进注释。）
    """
    if 0xD800 <= cp <= 0xDFFF or cp < 0 or cp > 0x10FFFF:
        return f"<{cp}>"
    return chr(cp)


def parse_ids(lines) -> dict[int, str]:
    """``cjk-decomp`` → ``{码点: IDS 表达式}``。

    键既可能是十进制码点（``10001:ra(㇑)``），也可能是字符本身（``⺀:rd(㇔)``）——
    两种都要认，只认一种会**静默丢掉一半表**。
    """
    out: dict[int, str] = {}
    for raw in lines:
        line = raw.rstrip("\n")
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, expr = line.split(":", 1)
        key = key.strip()
        expr = expr.strip()
        if not key or not expr:
            continue
        cp = int(key) if key.isdigit() else (ord(key) if len(key) == 1 else None)
        if cp is None or cp < 0 or cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
            continue      # 无效标量（含代理区）—— 见 _safe_chr 的说明
        out[cp] = expr
    return out


def expand_ids(cp: int, table: dict[int, str], max_depth: int = 1) -> list[str]:
    """把一个字展开成**部件序列**。``max_depth`` 是**分解层数**。

    ⚠️ 默认 1 层不是随手取的。IDS 表是**递归**的，往下追会一路拆到笔画级
    （实测：``海`` 追到第 3 层只剩 ``['㇔']`` —— 那是「点」这一笔）。笔画级不是
    子字符 tokenization（Si et al. 用的是部件），而且笔画只有几十种、序列却长出
    好几倍。1 层得到的才是「部件」：``汉 → ['氵','又']``。

    ⚠️ 而且**必须**有上限：IDS 表里存在互为部件的环，不设限会无限递归。

    ⚠️ 层数语义踩过一次坑：第一版把「还能不能再拆」的条件写成 ``depth > 0``，
    于是 ``max_depth=1`` 实际拆了**两层**（``汉`` 变成 ``['⺀','㇀','㇇','㇏']``，
    即笔画）。差一层看起来「也有分解」，但单元从部件变成了笔画 —— 而那正是
    这条基线要区分的东西。
    """
    if max_depth < 1:
        return [_safe_chr(cp)]
    expr = table.get(cp)
    if expr is None:
        return [_safe_chr(cp)]
    return _expand_expr(expr, table, max_depth - 1)


def _expand_expr(expr: str, table: dict[int, str], remaining: int) -> list[str]:
    """``remaining`` = 还允许往下拆几层（0 = 只拆这一层，部件即终端）。"""
    parts = split_components(expr)
    if len(parts) <= 1 and "(" not in expr:
        return [expr]
    out: list[str] = []
    for part in parts:
        if part.isdigit():                      # 部件写成十进制码点
            cp = int(part)
            if remaining >= 1 and cp in table:
                sub = _expand_expr(table[cp], table, remaining - 1)
                out.extend(sub or [_safe_chr(cp)])
            else:
                out.append(_safe_chr(cp))
            continue
        if "(" in part:
            if remaining < 1:
                out.append(part)                # 到层数上限：原样保留
                continue
            sub = _expand_expr(part, table, remaining - 1)
            # ⚠️ 展开成空**不能**当作「这个部件不存在」而丢掉 —— 那会静默改变
            #    这个字的分解（实测：``汉`` 整串变空，而脚本照常输出结果）。
            out.extend(sub if sub else [part])
            continue
        if len(part) == 1 and remaining >= 1 and ord(part) in table:
            sub = _expand_expr(table[ord(part)], table, remaining - 1)
            out.extend(sub if sub else [part])
        else:
            out.append(part)
    return out


def ids_stats(chars: set[str], table: dict[int, str], max_depth: int = 3) -> dict:
    """子字符臂的**可逆性预算**：分解覆盖率与歧义率。

    为什么必须量这两个数：分解**不是单射**（多个字可以有同一串部件），
    而本项目的管线要求 ``decode(encode(x)) == x``。唯一的诚实做法是量出
    歧义比例，并让有歧义的字在编码里多带一个「字本身」单元（见
    ``data/tokenizers.py`` 的 ``_build_subchar``）。
    """
    from collections import defaultdict

    units: dict[str, tuple[str, ...]] = {}
    for c in sorted(chars):
        u = expand_ids(ord(c), table, max_depth)
        units[c] = tuple(u)
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for c, u in units.items():
        groups[u].append(c)
    multi = sum(len(v) for v in groups.values() if len(v) > 1)
    sub = [c for c, u in units.items() if len(u) > 1]      # 真被拆开的字
    lens = [len(u) for u in units.values()]
    return {
        "chars": len(units),
        "decomposed": len(sub),
        "decomposed_share": len(sub) / max(1, len(units)),
        "distinct_unit_seqs": len(groups),
        "ambiguous_chars": multi,
        "ambiguous_share": multi / max(1, len(units)),
        "mean_units_per_char": sum(lens) / max(1, len(lens)),
        "units": units,
    }


def write_ids_table(chars: set[str], table: dict[int, str],
                    out: pathlib.Path, max_depth: int = 3) -> dict:
    """写出派生表：``字 \\t 部件序列（空格分隔）``，附带可逆性所需的统计。"""
    stats = ids_stats(chars, table, max_depth)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            "# 派生自 amake/cjk-decomp（Apache-2.0），递归 IDS 字形分解。\n"
            "# 再发布时请保留本声明；上游许可见 cjk-decomp 仓库的 LICENSE。\n"
        )
        fh.write("char\tunits\n")
        for c, u in sorted(stats["units"].items()):
            fh.write(f"{c}\t{' '.join(u)}\n")
    return stats


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="汉字分解表（IDS / Unihan）")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="从上游生成派生表")
    b.add_argument("--source", choices=("ids", "unihan"), default="ids")
    b.add_argument("--corpus", required=True, help="语料目录或文本文件")
    b.add_argument("--out", default=None)
    b.add_argument("--max-depth", type=int, default=1,
                   help="分解层数。1 = 部件层（子字符臂要的）；再往下会拆到笔画")
    b.add_argument("--only-chars", default=None,
                   help="只统计这些字（用于测试；缺省扫语料）")

    st = sub.add_parser("stats", help="打印派生的 IDS 表的可逆性预算")
    st.add_argument("--out", default=str(DEFAULT_IDS_TABLE))

    args = p.parse_args()

    if args.cmd == "stats":
        if not pathlib.Path(args.out).is_file():
            print(f"  没有 {args.out}。生成：python -m data.decomposition build "
                  f"--source ids --corpus corpus/wiki-330m")
            return 1
        from collections import defaultdict
        groups: dict[str, list[str]] = defaultdict(list)
        n = 0
        for raw in pathlib.Path(args.out).read_text(encoding="utf-8").splitlines():
            if not raw.strip() or raw.startswith("#") or raw.startswith("char\t"):
                continue
            c, u = raw.split("\t", 1)
            groups[u].append(c)
            n += 1
        multi = sum(len(v) for v in groups.values() if len(v) > 1)
        print(f"  表内字数 {n:,}；不同部件序列 {len(groups):,}；"
              f"歧义字 {multi:,}（{multi / max(1, n):.1%}）")
        return 0

    if args.source == "unihan":
        zip_path = fetch()
        rs, _member = read_unihan(zip_path)
        chars = corpus_chars(pathlib.Path(args.corpus))
        out = pathlib.Path(args.out or DEFAULT_TABLE)
        stats = write_table(rs, chars, out)
        print(f"  Unihan 里有 (部首,残余) 的字 {len(rs):,}")
    else:
        path = fetch_ids()
        table = parse_ids(path.read_text(encoding="utf-8").splitlines())
        chars = (set(args.only_chars) if args.only_chars
                 else corpus_chars(pathlib.Path(args.corpus)))
        out = pathlib.Path(args.out or DEFAULT_IDS_TABLE)
        stats = write_ids_table(chars, table, out, args.max_depth)
        print(f"  IDS 表条目 {len(table):,}（深度上限 {args.max_depth}）")

    print(f"  语料里的不同字 {stats['chars'] if 'chars' in stats else stats['chars_in_corpus']:,}")
    if "decomposed_share" in stats:
        print(f"  真被拆开的字 {stats['decomposed']:,}（{stats['decomposed_share']:.1%}）")
        print(f"  不同部件序列 {stats['distinct_unit_seqs']:,}；"
              f"歧义字 {stats['ambiguous_chars']:,}（{stats['ambiguous_share']:.1%}）")
        print(f"  平均每字 {stats['mean_units_per_char']:.2f} 个单元")
    else:
        print(f"  有 Unihan 分类的字 {stats['chars_with_rs']:,}"
              f"（{stats['coverage']:.1%}）；歧义字 {stats['chars_in_ambiguous_pairs']:,}"
              f"（{stats['ambiguity_share']:.1%}）")
    print(f"  已写入 {out}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
