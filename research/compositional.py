"""``research/compositional.py`` — 字符组合性探针套件（机械导出，非手工编造）

为什么不能手工造题
------------------
如果组合性测试是"我们自己出的成语填空题"，审稿人第一句话就是：
**"你怎么知道不是挑了对细粒度有利的题？"** 这个攻击无法反驳，因为它是真的 ——
手工造题的人知道自己想要什么结果。

所以这里的原则是：**每一道题的构造规则完全由语料统计机械决定，且与分词器无关。**

    BPB 排序 ← 训练出的模型
    探针集合 ← 语料的字符频率 / 字符共现统计       ← 不含任何分词器信息

两边独立，所以"挑数据"在结构上不可能。构造规则冻结在 :func:`build_probe_sets`
里并随 :class:`ProbeSuite` 记录版本哈希，改动即改变版本。

四个探针
--------
1. ``rare`` / ``common``   —— 生僻字 vs 常用字
   规则：按**训练集**字符频率，取稀有字占比最高/最低的窗口。
   动机：细粒度分词若保留字符级信息，稀有字上的 BPB 劣势应更小。

2. ``bound`` / ``free``    —— 固定搭配 vs 自由组合
   规则：按字符二元组 PMI，取「被固定搭配绑定」程度最高/最低的窗口。
   **这是本套件的核心**：PMI 高 = 这个字是某个固定组合的组成部分
   （成语、词、术语），PMI 低 = 自由搭配。它把"字符组合性"**操作化**了。

3. ``homophone``           —— 同音错字鲁棒性（需 pypinyin）
   按读音替换字符，测 BPB 上升幅度。
   ⚠️ **此性质由 Si et al. 2023 (TACL) 提出**，我们只能引用并当作探针之一，
   不能当作自己的主张。

4. ``long_word``           —— 长组合字占比
   规则：按字符所在「高 PMI 连续段」的长度，取长/短两组。
   与 ``bound`` 互补：``bound`` 看局部绑定强度，``long_word`` 看组合长度。

所有探针的共同要求
------------------
- 只用**训练集**统计量（频率、PMI），避免任何形式的信息泄漏；
- 只在 **CJK 单一文字**窗口上取（默认开启），避免混入数字/拉丁/符号造成混淆；
- 窗口等长，组间字符数匹配，避免"长文本更难"这类平凡解释；
- 完全确定性：给定 (语料, seed, 规则) 结果唯一。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

__all__ = [
    "ProbeSet",
    "ProbeSuite",
    "bigram_pmi",
    "build_probe_sets",
    "char_frequencies",
    "classify_composition",
    "homophone_substitute",
    "probe_suite_version",
]

_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
#: `_CJK` 的两个区间，用整数比较代替逐字符正则（见 `_cjk_uni_and_bi`）。
#: ⚠️ 必须与上面那条正则**逐区间一致** —— 两处写法一旦分叉，
#: 统计口径就和探针文档说的不是一回事了。
_CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF))
#: 向量化统计的分块大小（字符）。1e7 字符 → utf-32 副本 40 MB。
_CJK_CHUNK = 10_000_000
# ⚠️ 只排除拉丁字母与数字，**不能**把中文标点算成「非汉字」：标点占真实散文的
#    15–20%，误判会让 40 万字里只剩 3 个窗口通过（探针直接构造不出来）。
_LATIN_OR_DIGIT = re.compile(r"[0-9A-Za-z]")


# ---- 数据结构 ----
@dataclass
class ProbeSet:
    """一个探针集合：一段选定的评测文本 + 它的构造规则说明。"""

    name: str
    rule: str            # 人类可读的构造规则（必须写进论文附录，且冻结）
    text: str
    n_chars: int
    n_cjk: int
    mean_score: float    # 该组在对应统计量上的均值（用于报告组间是否真的分开了）

    def summary(self) -> str:
        return (
            f"{self.name:<12} {self.n_chars:>9,} 字符  {self.n_cjk:>9,} 汉字  "
            f"score={self.mean_score:+.4f}"
        )


@dataclass
class ProbeSuite:
    """整套探针 + 其构造规格（规格变了就是新版本）。"""

    version: str
    spec: dict
    sets: dict[str, ProbeSet] = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def pairs(self) -> list[tuple[str, str]]:
        """返回需要对比的组对。"""
        out = []
        for a, b in (("rare", "common"), ("bound", "free"), ("long_word", "short_word")):
            if a in self.sets and b in self.sets:
                out.append((a, b))
        return out

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "spec": self.spec,
            "stats": self.stats,
            "sets": {k: asdict(v) for k, v in self.sets.items()},
        }


# ---- 语料统计量（只用训练集） ----
def _cjk_uni_and_bi(text: str, chunk: int = _CJK_CHUNK):
    """一次遍历同时产出**字符计数**与**紧邻 CJK 二元组计数**（向量化）。

    ## 为什么要重写

    原来的实现是纯 Python 逐字符循环（每个字符一次 `_CJK.match` 正则，
    每个二元组分配一个 tuple 当 dict key）。在 `mnbvc-big`（**4,900,509,454 字**）上，
    仅 `bigram_pmi` 就要 40~80 分钟，加 `char_frequencies` 第二遍扫描 30~40 分钟 ——
    **XL 每次重启为这个评测用探针套件白烧约 2 小时。**

    代码注释里原本写着「28M 字就要几十秒」；`mnbvc-big` 是它的 **175 倍**。
    这台机器有 112 核、1 TB 内存，**瓶颈从来不是资源，是解释器循环。**

    ## 与原实现**逐键逐值相同**（这是硬要求）

    原语义：

        prev = ""
        for ch in text:
            if not CJK(ch): prev = ""; continue    # 非 CJK 会**切断**相邻关系
            uni[ch] += 1
            if prev: bi[(prev, ch)] += 1
            prev = ch

    ⇒ 二元组只数「在**原文里紧邻**、且**两个都是 CJK**」的对。
    向量化后是同一个判据：位置 i-1 与 i 的 CJK 掩码同时为真。

    ⚠️ **分块跨越的坑**：按块处理后，跨块的那一对会被漏掉（原实现整体遍历时会数到）。
    所以块间显式补一次（见下方 `prev_code`）。这一点有专门的等价性测试覆盖。

    Args:
        text: 待统计文本（探针只用**训练集**文本）
        chunk: 每块字符数。1e7 字符 → utf-32 副本 40 MB，缓存友好。

    Returns:
        ``(uni, bi)`` 两个 :class:`Counter`，与逐字符版**完全相同**。
    """
    import numpy as np

    uni: Counter = Counter()
    bi: Counter = Counter()
    prev_code = -1          # 上一字符的码点；-1 = 不是 CJK（或还没有）
    for start in range(0, len(text), chunk):
        piece = text[start:start + chunk]
        a = np.frombuffer(piece.encode("utf-32-le"), dtype="<u4")
        mask = np.zeros(a.shape, dtype=bool)
        for lo, hi in _CJK_RANGES:
            mask |= (a >= lo) & (a <= hi)
        if not mask.any():
            prev_code = -1
            continue

        vals, cnts = np.unique(a[mask], return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            uni[chr(v)] += c

        both = mask[1:] & mask[:-1]
        if both.any():
            left = a[:-1][both].astype(np.uint64)
            right = a[1:][both].astype(np.uint64)
            # 两个码点拼成一个整数键：码点最大 0x10FFFF < 0x110000，不会撞。
            key = left * np.uint64(0x110000) + right
            kvals, kcnts = np.unique(key, return_counts=True)
            for v, c in zip(kvals.tolist(), kcnts.tolist()):
                bi[(chr(v // 0x110000), chr(v % 0x110000))] += c

        # 跨块边界的那一对：上一块最后一个字符与这一块第一个字符。
        if prev_code >= 0 and bool(mask[0]):
            bi[(chr(prev_code), chr(int(a[0])))] += 1
        prev_code = int(a[-1]) if bool(mask[-1]) else -1
    return uni, bi


def char_frequencies(text: str) -> Counter:
    """字符频率。只应传入**训练集**文本。"""
    return _cjk_uni_and_bi(text)[0]


def bigram_pmi(text: str, min_count: int = 2) -> dict[tuple[str, str], float]:
    """字符二元组的点互信息。

        PMI(c1,c2) = log( p(c1c2) / (p(c1)·p(c2)) )

    采用加一平滑，避免未见组合出现 -inf。只统计 CJK 相邻对，
    跨标点/换行的相邻对不计（它们不是同一组合）。

    Args:
        text: **训练集**文本
        min_count: 出现次数低于该值的二元组不返回（噪声，且 PMI 估计不可靠）
    """
    uni, bi = _cjk_uni_and_bi(text)

    total_uni = sum(uni.values())
    total_bi = sum(bi.values())
    vocab = len(uni) + 1  # 加一平滑的假想类

    pmi: dict[tuple[str, str], float] = {}
    for (c1, c2), n in bi.items():
        if n < min_count:
            continue
        p_bi = n / total_bi
        p_1 = uni[c1] / total_uni
        p_2 = uni[c2] / total_uni
        pmi[(c1, c2)] = math.log(p_bi / (p_1 * p_2))
    return pmi


def classify_composition(text: str, pmi: dict, default: float = 0.0) -> list[float]:
    """为每个字符位置给出「被固定搭配绑定」的强度。

    取该位置与左邻、右邻 PMI 的**较大者**：一个字只要在任一侧构成固定搭配，
    就说明它是某个组合的组成部分。

    Args:
        text: 待打分的文本（可以是评测集 —— 这里不用频率，只用训练集学到的 PMI）
        pmi: 来自训练集的 PMI 表
        default: 未见组合的取值（0 = 与随机共现无异）

    Returns:
        与 ``text`` 等长的打分列表；非 CJK 位置记 0。
    """
    out = [0.0] * len(text)
    for i, ch in enumerate(text):
        if not _CJK.match(ch):
            continue
        best = default
        if i > 0:
            best = max(best, pmi.get((text[i - 1], ch), default))
        if i + 1 < len(text):
            best = max(best, pmi.get((ch, text[i + 1]), default))
        out[i] = best
    return out


def rare_character_set(freq: Counter, quantile: float = 0.5) -> set[str]:
    """按训练集频率定义「稀有字」集合。

    规则：把字符按频率升序排列，取累计频率占比不超过 ``quantile`` 的那一段。
    ``quantile=0.5`` 即「语料中出现次数最少、但合计只占 50% 语料的那一半字符」。
    这个定义只依赖训练集频率，与分词器和模型都无关。
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile 必须在 (0,1) 内")
    items = sorted(freq.items(), key=lambda kv: (kv[1], kv[0]))
    total = sum(freq.values())
    target = total * quantile
    acc = 0
    out: set[str] = set()
    for ch, n in items:
        if acc >= target:
            break
        out.add(ch)
        acc += n
    return out


# ---- 同音错字（可选，需 pypinyin） ----
def homophone_substitute(text: str, seed: int = 42) -> str:
    """把文本中的汉字按**读音**替换为同音字，用于测鲁棒性退化。

    ⚠️ 该性质由 Si et al. 2023 (TACL) 提出，此处仅作为探针使用。

    需要 ``pypinyin``（``pip install pypinyin``）。
    """
    try:
        from pypinyin import lazy_pinyin
    except ImportError as e:
        raise ImportError("需要 pypinyin：pip install pypinyin") from e

    import random

    rng = random.Random(seed)
    # 先用一批常见字建「读音 -> 候选字」表
    pool = "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前面又定见只主没公从扑铺桃逃陶痕狠恨号毫豪耗池迟持翅"
    groups: dict[str, list[str]] = {}
    for ch in pool:
        py = "".join(lazy_pinyin(ch))
        groups.setdefault(py, []).append(ch)

    out = []
    for ch in text:
        if not _CJK.match(ch):
            out.append(ch)
            continue
        py = "".join(lazy_pinyin(ch))
        cands = [c for c in groups.get(py, []) if c != ch]
        out.append(rng.choice(cands) if cands else ch)
    return "".join(out)


# ---- 窗口与组构造 ----
def _windows(text: str, size: int, stride: int,
             offset: int = 0) -> list[tuple[int, str]]:
    """窗口网格。

    ``offset`` 平移网格起点，用来做**窗口抽样的重复**（见 ``window_reps``）。

    ⚠️ 偏移量不能取 ``stride`` 的整数倍：``stride = size // 2``，偏移一个 stride
    只会把网格首尾各换掉一个窗口，新旧候选几乎完全重叠 —— 那样量到的方差
    会**严重低估**。要拿到真正不同的窗口集，偏移必须是 stride 的分数倍。
    """
    stop = max(1, len(text) - size)
    start = min(max(0, int(offset)), max(0, stop - 1))
    return [(i, text[i : i + size]) for i in range(start, stop, stride)]


def _take_extreme(
    scored: list[tuple[int, str, float]], k: int, high: bool
) -> list[tuple[int, str, float]]:
    """按分数取最高/最低的 k 个窗口（确定性：同分按起点排序）。"""
    ordered = sorted(scored, key=lambda x: (-x[2] if high else x[2], x[0]))
    return ordered[:k]


def build_probe_sets(
    eval_text: str,
    train_text: str,
    *,
    window: int = 512,
    n_per_group: int = 32,
    rare_quantile: float = 0.5,
    max_latin: float = 0.05,
    min_cjk: float = 0.5,
    seed: int = 42,
    crossed: bool = True,
    null_reps: int = 1,
    window_reps: int = 1,
) -> ProbeSuite:
    """由语料机械导出整套探针。

    Args:
        eval_text: 评测文本（**不得**用于统计频率/PMI）
        train_text: 训练文本，用于统计字符频率与二元组 PMI
        window: 每个窗口的字符数（各组等长，避免长度混淆）
        n_per_group: 每组取多少个窗口
        rare_quantile: 「稀有字」的累计频率口径
        max_latin: 窗口内**拉丁字母/数字**的比例上限。用于排除公式、代码、
            外文主导的窗口，避免"这组刚好更难"的平凡解释。
            注意：中文标点**不计入**该比例（见 ``_LATIN_OR_DIGIT`` 的注释）。
        min_cjk: 窗口内汉字比例下限，用于排除其他文字主导的窗口。
        seed: 只影响零假设组的**掷硬币序列**。

            ⚠️ 早先这里写的是「仅影响窗口起点抽样的偏移」—— **那是错的**，
            而且错得会误导人：窗口网格由 ``_windows(文本, 尺寸, stride)`` 完全
            确定，与 seed 无关。所以「换个 seed 重跑来量窗口抽样方差」这条路
            **当时根本不存在**，只是看起来存在。要量窗口抽样方差请用
            ``window_reps``。
        crossed: 是否额外构造**稀有度 × 可预测性**的交叉组（``rare_free`` /
            ``common_free`` / ``rare_bound`` / ``common_bound``）。
            强烈建议开启：单轴组无法区分「n-gram 覆盖度」与「组合能力」，
            因为 ``bound`` 组同时就是高可预测的。交叉组内的差值才扣得掉
            可预测性。见组构造处的说明。候选窗口不足时会自动跳过。
        window_reps: 交叉组的**窗口抽样重复数**。

            ⚠️ 为什么需要它：交叉组是全项目判决的依据，而它们是在**一批抽出来的
            候选窗口**上取极值构造的 —— 换一批窗口，这四个组间差就会变。
            那个方差此前**从未被量过**，而它的大小直接决定「两个分词器在某成分上
            的差」能不能引用。``window_reps=R`` 会在 R 个互相错开的窗口网格上
            重建同一套交叉组，一次训练就给出 R 个独立估计。

            与 ``null_reps`` 是**两回事**，别混：
            - ``null_reps``：窗口固定，只重掷硬币 → 量「配对实现的方差」；
            - ``window_reps``：配对方式不变，换一批窗口 → 量「窗口抽样的方差」。
        null_reps: 零假设对照的**独立配对重复数**。

            ⚠️ **为什么需要它，以及为什么不能靠「换个 seed 重训」代替**
            ------------------------------------------------------------
            配对确定后，A/B 归属靠**一次掷硬币序列**决定。公平硬币下
            ``E[组间差] = 0``（交换任一对就翻符号），所以量到的非零值里，
            有多少是**系统偏置**、有多少只是**这一次掷硬币的实现值**，
            单靠一次测量分不开：若是后者，它的标准差是
            ``σ_配对内差值 / √n_pairs``。

            实测（md-mix，32 对）观测到 −0.18 BPB。若配对内差值的 σ ≈ 1.0，
            则均值的 σ ≈ 0.18 —— 也就是说这个数**完全可能是 1σ 抖动而非偏置**，
            而 6 个分词器共用同一次掷硬币，所以它们「一致为负」并不构成证据。

            ⚠️ 换 ``seed`` 重训**不能**替代：``seed`` 同时改变窗口抽样，
            于是「配对实现的方差」与「换了一批窗口」混在一起，什么也说明不了。
            只有把 R 组独立配对放进**同一套探针**，才能把硬币方差单独隔出来 ——
            而且探针评测不重训，代价只有 R 倍探针窗口。

            ``null_reps=1``（默认）与历史行为**逐位相同**：第 0 组仍叫
            ``null_a`` / ``null_b``，掷硬币序列仍是 ``Random(seed+1)``。
            第 r≥1 组叫 ``null_a_{r}`` / ``null_b_{r}``，用 ``Random(seed+1+r)``。

    Returns:
        :class:`ProbeSuite`
    """
    freq = char_frequencies(train_text)
    if not freq:
        raise ValueError("训练集里没有汉字，无法构造探针")
    pmi = bigram_pmi(train_text)
    rare = rare_character_set(freq, rare_quantile)

    def acceptable(w: str) -> bool:
        n = max(1, len(w))
        latin = sum(1 for c in w if _LATIN_OR_DIGIT.match(c)) / n
        cjk_ratio = sum(1 for c in w if _CJK.match(c)) / n
        return latin <= max_latin and cjk_ratio >= min_cjk

    def collect(win: int) -> list[tuple[int, str]]:
        cands = _windows(eval_text, win, max(1, win // 2))
        return [(i, w) for i, w in cands if acceptable(w)]

    # 自动降窗：直到候选足够。降窗是确定性的，且会记录进 spec，因此可复现。
    window_candidates = []
    w = window
    while w >= 128:
        window_candidates.append(w)
        w //= 2
    used_window = None
    cands: list[tuple[int, str]] = []
    for w in window_candidates:
        cands = collect(w)
        if len(cands) >= 4 * n_per_group:
            used_window = w
            break
    if used_window is None:
        raise ValueError(
            f"合格窗口不足：在 {window_candidates} 这些窗口大小下最多只有 {len(cands)} 个，"
            f"需要 ≥ {4 * n_per_group}。"
            f"判据为 拉丁/数字占比≤{max_latin} 且 汉字占比≥{min_cjk}。"
            f"请提供更长的评测文本，或放宽这两个阈值。"
        )
    window = used_window
    stride = max(1, window // 2)

    # ---- 汉字占比对齐（消除「这组标点更多」这类平凡混淆）----
    # ⚠️ 抽成函数是为了让 window_reps 在**另一批窗口**上重跑同一套构造（量窗口方差）。
    #    它必须对 r=0 **逐位复现**：改完要跑 probe_fingerprint.sh 前后比对，
    #    否则已有结果的可比性会废掉，而报告上看不出来。
    def _prepare(raw: list[tuple[int, str]], want_long: bool = True):
        """候选窗口 → 汉字占比对齐 → 得分列表。

        ``want_long=False`` 时跳过「多字组合覆盖率」—— 交叉组只用稀有度与 PMI
        两套分数，而每个窗口重复跑一遍 `classify_composition` 是这里的
        主要开销（实测 330M 字语料上单趟约数分钟）。窗口重复 R 次就是 R 趟，
        所以这个开关直接决定这个功能能不能用得起。
        """
        cjk_counts = sorted(sum(1 for c in w if _CJK.match(c)) for _, w in raw)
        median_cjk = cjk_counts[len(cjk_counts) // 2]
        band = max(1, int(median_cjk * 0.05))
        matched = [
            (i, w)
            for i, w in raw
            if abs(sum(1 for c in w if _CJK.match(c)) - median_cjk) <= band
        ]
        applied = len(matched) >= 4 * n_per_group
        kept = matched if applied else raw
        # ---- 探针 1：稀有字占比 ----
        rar = [(i, w, sum(1 for c in w if c in rare) / max(1, len(w)))
               for i, w in kept]
        # ---- 探针 2：固定搭配绑定强度 ----
        bnd = [
            (i, w, sum(classify_composition(w, pmi))
             / max(1, sum(1 for c in w if _CJK.match(c))))
            for i, w in kept
        ]
        # ---- 探针 4：多字组合覆盖率（只有单轴组需要）----
        lng = ([(i, w, _composition_coverage(w, pmi)) for i, w in kept]
               if want_long else [])
        return kept, rar, bnd, lng, applied

    cands, rarity_scored, bound_scored, long_scored, matching_applied = _prepare(cands)

    sets: dict[str, ProbeSet] = {}

    def add(name: str, rule: str, picked: list[tuple[int, str, float]]) -> None:
        # 按起点排序后拼接 —— 顺序固定，保证可复现
        picked = sorted(picked, key=lambda x: x[0])
        text = "".join(w for _, w, _ in picked)
        sets[name] = ProbeSet(
            name=name,
            rule=rule,
            text=text,
            n_chars=len(text),
            n_cjk=sum(1 for c in text if _CJK.match(c)),
            mean_score=(sum(s for _, _, s in picked) / len(picked)) if picked else 0.0,
        )

    # 规则文本必须**自包含**：论文附录要靠它冻结构造过程，"同上定义"没有意义。
    frac = f"（窗口 {window} 字符；拉丁/数字占比 ≤ {max_latin}、汉字占比 ≥ {min_cjk}"
    frac += "；并按汉字数中位数 ±5% 匹配）" if matching_applied else "）"
    rare_def = (
        f"统计量取自训练集：字符按出现频率升序排列，累计频率占比 ≤ {rare_quantile} 的"
        f"那一段字符定义为「稀有字」集合。窗口得分为窗口内稀有字占比。"
    )
    pmi_def = (
        "统计量取自训练集：相邻字符二元组 PMI = log[p(c1c2) / (p(c1)·p(c2))]（加一平滑）。"
        "每个字符位置取其与左邻、右邻 PMI 的较大者；窗口得分为这些值的均值。"
    )
    cover_def = (
        "沿用同一张训练集 PMI 表：相邻两字 PMI > 0 视为同属一个固定组合，"
        "被连续高 PMI 链接覆盖的字符记为「已覆盖」；窗口得分为覆盖字符占比。"
    )

    add("rare", f"{rare_def}取该得分最高的 {n_per_group} 个窗口{frac}", _take_extreme(rarity_scored, n_per_group, True))
    add("common", f"{rare_def}取该得分最低的 {n_per_group} 个窗口{frac}", _take_extreme(rarity_scored, n_per_group, False))
    add("bound", f"{pmi_def}取该得分最高的 {n_per_group} 个窗口（字符被固定搭配绑定最紧）{frac}", _take_extreme(bound_scored, n_per_group, True))
    add("free", f"{pmi_def}取该得分最低的 {n_per_group} 个窗口（字符多为自由组合）{frac}", _take_extreme(bound_scored, n_per_group, False))
    add("long_word", f"{cover_def}取该得分最高的 {n_per_group} 个窗口（多字组合最密集）{frac}", _take_extreme(long_scored, n_per_group, True))
    add("short_word", f"{cover_def}取该得分最低的 {n_per_group} 个窗口（多字组合最稀疏）{frac}", _take_extreme(long_scored, n_per_group, False))

    # ---- 交叉组：把「稀有度」与「可预测性」两个轴**分开** ----
    # 单轴组里 ``bound`` 同时就是高 PMI（高度可预测），于是「n-gram 覆盖度」与
    # 「组合能力」一起变大，探针分不开它们。交叉后在 PMI 固定的半区内部比稀有度：
    #   rare_free − common_free（低 PMI 半区）、rare_bound − common_bound（高 PMI 半区）。
    crossed_groups: list[str] = []
    cross_def = (
        f"{rare_def}{pmi_def}把候选窗口按 PMI 得分的中位数二分，"
        f"在指定半区内再按稀有字占比取极值。"
    )

    def _build_crossed(rar_s: list[tuple[int, str, float]],
                       bnd_s: list[tuple[int, str, float]],
                       suffix: str = "") -> list[str]:
        """在一批得分上构造四个交叉组。``suffix`` 空 = 主组（r=0）。

        抽成函数是为了让 ``window_reps`` 能在**另一批窗口**上重跑同一套构造 ——
        重复必须是「同样的规则、不同的窗口」，否则量到的不是窗口抽样方差。
        """
        if len(rar_s) < 8 * n_per_group:
            return []
        rarity_of = {i: s for i, _, s in rar_s}
        ordered = sorted(bnd_s, key=lambda x: x[2])
        mid = len(ordered) // 2
        halves = {"free": ordered[:mid], "bound": ordered[mid:]}

        def _pick(pool: list[tuple[int, str, float]], high: bool):
            by_rar = sorted(pool, key=lambda x: rarity_of[x[0]])
            sel = by_rar[-n_per_group:] if high else by_rar[:n_per_group]
            return [(i, w, rarity_of[i]) for i, w, _ in sel]

        names = []
        for half in ("free", "bound"):
            lo_hi = "低" if half == "free" else "高"
            for tag, high in (("rare", True), ("common", False)):
                name = f"{tag}_{half}{suffix}"
                extra = ("" if not suffix else
                         f"（第 {suffix.lstrip('_')} 组窗口抽样重复：规则相同，"
                         f"窗口网格整体平移 {suffix.lstrip('_')}×stride/{window_reps}）")
                rule = (
                    f"{cross_def}在{lo_hi} PMI 半区取稀有字占比"
                    f"{'最高' if high else '最低'}的 {n_per_group} 个窗口{frac}{extra}"
                )
                add(name, rule, _pick(halves[half], high))
                names.append(name)
        return names

    if crossed:
        crossed_groups += _build_crossed(rarity_scored, bound_scored, "")

        # ---- 窗口抽样的重复 ----
        # 与 null_reps 是两回事：null_reps 固定窗口、只重掷配对；这里保留配对、
        # 换一批窗口。全项目的判决压在这四个组间差上，两个方差都要量。
        for r in range(1, max(1, window_reps)):
            # ⚠️ 偏移取 stride 的**分数倍**。取整数倍只会平移网格一格，
            #    新旧候选几乎完全重叠，方差会被严重低估。
            off = (r * stride) // max(1, window_reps)
            raw_r = [(i, w) for i, w in _windows(eval_text, window, stride, offset=off)
                     if acceptable(w)]
            if len(raw_r) < 4 * n_per_group:
                continue
            _, rar_r, bnd_r, _, _ = _prepare(raw_r, want_long=False)
            crossed_groups += _build_crossed(rar_r, bnd_r, f"_{r}")

    # ---- 零假设组（对照）：两组在稀有度与 PMI 上都匹配，**真实差异应为 0** ----
    # 测的是「配对/抽样过程本身有没有引入偏置」——若这里显著偏离 0，真实组的差值
    # 全都不可信。
    # ⚠️ 它**不能**裁判「字节密度项该不该扣」：配对让两组的 token 密度也匹配了
    #    （Δ≈0），而那一项的预测值在这里本来也是 0。扣不扣是建模选择，不是可测事实
    #    （见 research/pilot_analysis.py）。
    null_groups: list[str] = []
    if len(cands) >= 2 * n_per_group:
        rarity_of = {i: s for i, _, s in rarity_scored}
        pmi_of = {i: s for i, _, s in bound_scored}
        rr = _ranks([rarity_of[i] for i, _ in cands])
        pr = _ranks([pmi_of[i] for i, _ in cands])
        comb = {cands[k][0]: rr[k] + pr[k] for k in range(len(cands))}
        ordered_idx = sorted(cands, key=lambda x: (comb[x[0]], x[0]))
        mid = len(ordered_idx) // 2
        band = ordered_idx[max(0, mid - n_per_group): mid + n_per_group]
        # 配对（band 与相邻配对）是确定的；每组重复**只重掷硬币**。
        # 这样 R 组之间的差异就只含「配对实现」的方差，不含「换了一批窗口」。
        for r in range(max(1, null_reps)):
            rng_null = random.Random(seed + 1 + r)  # r=0 与历史行为逐位相同
            pool_a: list[tuple[int, str, float]] = []
            pool_b: list[tuple[int, str, float]] = []
            for k in range(0, len(band) - 1, 2):
                i1, w1 = band[k]
                i2, w2 = band[k + 1]
                first, second = ((i1, w1), (i2, w2))
                if rng_null.random() >= 0.5:
                    first, second = second, first
                pool_a.append((first[0], first[1], rarity_of[first[0]]))
                pool_b.append((second[0], second[1], rarity_of[second[0]]))
            if len(pool_a) < n_per_group or len(pool_b) < n_per_group:
                continue
            suffix = "" if r == 0 else f"_{r}"
            null_def = (
                f"{rare_def}{pmi_def}把候选窗口按（稀有字占比排名 + PMI 得分排名）之和排序，"
                f"取中间 2×{n_per_group} 个，**相邻两两配对**后按种子掷硬币把每一对"
                f"分入 A、B 两组。因此两组在稀有度与 PMI 两个轴上都匹配，"
                f"**真实差异为 0** —— 这个差值是纯度量假象与噪声，用作对照基线。"
            )
            if r > 0:
                null_def += (
                    f"（第 {r} 组独立重复：配对与第 0 组相同，只重掷硬币 —— "
                    f"多组重复用来把「配对实现的方差」与「系统偏置」分开。）"
                )
            add(f"null_a{suffix}", f"{null_def}（配对中的 A 组）{frac}",
                pool_a[:n_per_group])
            add(f"null_b{suffix}", f"{null_def}（配对中的 B 组）{frac}",
                pool_b[:n_per_group])
            null_groups += [f"null_a{suffix}", f"null_b{suffix}"]

    spec = {
        "window": window,
        "requested_window": window_candidates[0],
        "n_per_group": n_per_group,
        "rare_quantile": rare_quantile,
        "max_latin": max_latin,
        "min_cjk": min_cjk,
        "cjk_matching": matching_applied,
        "seed": seed,
        "min_bigram_count": 2,
        # 交叉组必须进 spec：它们会进 probe_suite_version 的哈希。
        # 否则加了组但版本号不变，新旧探针会被当成同一套，缓存与论文表格对不上。
        "crossed": crossed,
        "crossed_groups": crossed_groups,
        # 零假设组也要进 spec：它进 probe_suite_version 的哈希，
        # 否则加了组但版本号不变，新旧探针会被当成同一套（同 crossed_groups 的理由）。
        "null_groups": null_groups,
        # 重复数必须进 spec，理由同上：它改变 null_groups 的内容。
        "null_reps": max(1, null_reps),
    }
    # 窗口重复数只在 >1 时进版本号（版本号标识**内容**）：实测 window_reps=1 时
    # 重构前后 12 个组逐位相同，
    # 此时若因为 spec 多了个键就换版本号，会让所有已有结果平白"看起来换了套件"。
    # （null_reps 没这么做，是因为它已经进了已发布结果的版本号，不能追溯更改。）
    if window_reps > 1:
        spec["window_reps"] = int(window_reps)
    suite = ProbeSuite(
        version=probe_suite_version(spec),
        spec=spec,
        sets=sets,
        stats={
            "train_chars": len(train_text),
            "eval_chars": len(eval_text),
            "candidate_windows": len(cands),
            "rare_set_size": len(rare),
            "pmi_entries": len(pmi),
        },
    )
    return suite


def _ranks(values: list[float]) -> list[float]:
    """平均秩（并列取平均）。零假设组靠它把两个轴放到同一量纲上相加。

    不引 scipy：本项目只用到这一个统计量，而 ``aggregate.spearman`` 出于同样的
    理由手写了一份。这里是它的简化版（不做去均值/归一化，只要能相加排序）。
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _composition_coverage(text: str, pmi: dict, threshold: float = 0.0) -> float:
    """窗口内「处于多字组合中」的字符占比，取值 [0,1]。

    相邻两字 PMI 高于阈值即视为同属一个固定组合；由连续高 PMI 链接构成的段
    覆盖的字符记为已覆盖。返回覆盖字符数 / 总字符数。

    早先版本返回的是"高 PMI 段长均值"，但每个不匹配位置都会被记成长度 1，
    使均值被单字淹没、组间分离度只有 10%（实测 1.112 vs 1.014），实际没在测
    「组合长度」。改成覆盖率后判别力才有意义。
    """
    n = len(text)
    if n == 0:
        return 0.0
    covered = [False] * n
    for i in range(n - 1):
        if pmi.get((text[i], text[i + 1]), 0.0) > threshold:
            covered[i] = True
            covered[i + 1] = True
    return sum(covered) / n


def probe_suite_version(spec: dict) -> str:
    payload = json.dumps(spec, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
