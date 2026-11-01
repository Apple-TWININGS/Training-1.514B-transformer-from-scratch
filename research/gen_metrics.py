"""生成侧的字符/ token 级度量 —— 全部可机械判定，不做语义判断。

为什么单独成模块
----------------
`research/qualitative.py` 只数「生成了多少字」，那是**无法支撑任何主张**的读数：
字数多既可能是模型更强，也可能只是它复读得更久。要把它变成一根标尺，需要四个
彼此独立的轴，而且每个轴都要能抵住同一类反驳 —— **「这个指标涨了，只是因为它写得更长」**。

四条轴与各自的长度陷阱
----------------------
1. **长度**：``n_chars``（去 U+FFFD）与 ``n_chars_eff``（再折叠末尾重复块）。
   两者**必须成对报** —— 折叠前后差多少，就是「有效内容」与「复读」的分界。
2. **重复**：``rep3`` / ``rep4``（n-gram 重复率）、``lrs_chars``（最长重复子串）、
   ``tok_rep_rate``（token 空间）。前三个都与长度弱相关，所以长度一并给出。
3. **退化模式**：``cycle_chars``（短周期循环，|u|≤12）与 ``punct_cycle_chars``
   （纯标点循环，|u|≤6 且 u 全是标点）。⚠️ 这一轴**必须单列**：
   字符级循环长度的期望值天然按 token 粒度放缩 —— 一个重复 token 展开成
   ``bytes_per_token`` 个字节。所以同时给出 ``tok_cycle_tokens``（token 空间，
   与粒度无关）与 ``@192B`` 版本（等字节口径）。
4. **成句性**：只用**可机械判定**的代理量（句末标点密度、平均句长、标点/汉字比）。
   ⚠️ 本模块**不测语义连贯**，也不该有人拿它当连贯性证据：这些是 110M 字符级基座，
   输出本来就是碎片。

粒度校正
--------
``truncate_bytes`` + ``payload_at`` 给出「等字节口径」：把每条输出截到**相同字节预算**
（192 B，恰好等于 ``byte`` 臂在 192 token 预算下写出的字节数）。这是生成侧对
「扣掉字节密度假象」的直接对应物 —— 原始口径下粗粒度臂写出的文本更多，
等字节口径下这个免费的额外材料被收走。

用法::

    from research.gen_metrics import payload_metrics_at
    m = payload_metrics_at(text, gen_ids, n_tokens=192, family="bpe-32000")
"""

from __future__ import annotations

import unicodedata
from collections import Counter

from research.compositional import _CJK

#: 末尾重复块的单元长度上限。超过这个长度的"复读"已经不是退化循环，
#: 而是模型在重述一段话 —— 那不该被当作复读扣掉。
TAIL_UNIT_MAX = 64
#: 短周期循环的单元上限（字符）。12 覆盖「黛西的母親相處，」这类 8 字循环。
CYCLE_UNIT_MAX = 12
#: 等字节口径的预算：``byte`` 臂 1 token = 1 字节，192 token 恰好 192 字节。
EQ_BYTES = 192
#: `tail_repeat_block` 对每个周期从最长倍数往回收的步数上限（见该函数 docstring）。
RETRY_MAX = 4

REPLACEMENT = "\ufffd"


def is_cjk(ch: str) -> bool:
    return bool(_CJK.match(ch))


def is_punct(ch: str) -> bool:
    """Unicode 标点类别 ``P*``。⚠️ 不含空格、符号（``S*``）与 U+FFFD。"""
    return unicodedata.category(ch).startswith("P")


def payload(text: str) -> str:
    """载荷文本：去掉 U+FFFD 截断残骸，让长度读数不被字节边界污染。

    ⚠️ ``byte`` 家族的 U+FFFD 是**分词方式的结构性代价**（1 token = 1 字节，
    预算用完必然切在字符中间），不是模型吐了乱码。计数时剔掉，
    但条数要在报告里单独报（``n_repl``），不能被静默吞掉。
    """
    return text.replace(REPLACEMENT, "")


def truncate_bytes(text: str, n_bytes: int = EQ_BYTES) -> str:
    """取**字节数**不超过 ``n_bytes`` 的最长前缀（按 UTF-8 计算，不切开字符）。"""
    enc = text.encode("utf-8")
    if len(enc) <= n_bytes:
        return text
    return enc[:n_bytes].decode("utf-8", errors="ignore")


def tail_repeat_block(s: str, unit_max: int = TAIL_UNIT_MAX) -> tuple[int, int]:
    """末尾重复块 → ``(单元长度, 重复次数)``；没有则 ``(0, 1)``。

    定义（报告里逐字照抄这条）：找出**最长的**后缀 ``u^k``（``k ≥ 2``，
    ``|u| ≤ unit_max``，且 ``u`` 是**原语**，即 ``u`` 自身不是更短串的重复）。
    返回 ``(|u|, k)``；多个候选取 ``|u|*k`` 最大者。

    对每个周期 ``p``，块长必须是 ``p`` 的整数倍，所以从最大的倍数往回收；
    ⚠️ 回退次数上限 ``RETRY_MAX``（4）。不设上限时，全同字符的长串会让
    ``p`` 小、倍数大，内层退格退到 ``k=2`` 才停 —— 那是 O(n²) 次字符串比较。
    """
    n = len(s)
    best = (0, 1)
    for p in range(1, min(unit_max, n // 2) + 1):
        k = n // p
        for _ in range(RETRY_MAX):
            if k < 2:
                break
            m = k * p
            block = s[n - m:]
            unit = block[:p]
            if block == unit * k:
                # 单元非原语时真实周期更短，会由更小的 p 命中同一个块长
                if _is_primitive(unit) and m > best[0] * best[1]:
                    best = (p, k)
                break
            k -= 1
    return best


def _is_primitive(u: str) -> bool:
    """``u`` 是否为原语（不可写成更短串的整数次幂）。"""
    n = len(u)
    for p in range(1, n // 2 + 1):
        if n % p == 0 and u == u[:p] * (n // p):
            return False
    return True


def longest_cycle(s: str, unit_max: int = CYCLE_UNIT_MAX, min_reps: int = 3,
                  unit_ok=None) -> tuple[int, int]:
    """最长的短周期块 → ``(块长字符数, 重复次数)``。

    实现：对每个周期 ``p ∈ [1, unit_max]``，取所有 ``s[i] == s[i+p]`` 的连续段，
    段长 ``L`` 对应块长 ``L+p``、重复 ``(L+p)/p`` 次。``unit_ok`` 可对单元加谓词
    （标点循环用它）。取块长最大者。
    """
    n = len(s)
    best = (0, 0)
    for p in range(1, unit_max + 1):
        if p * min_reps > n:
            break
        i = 0
        while i < n - p:
            if s[i] != s[i + p]:
                i += 1
                continue
            j = i
            while j < n - p and s[j] == s[j + p]:
                j += 1
            block = j + p - i
            reps = block // p
            if reps >= min_reps and block > best[0]:
                unit = s[i:i + p]
                if unit_ok is None or unit_ok(unit):
                    best = (block, reps)
            i = j + 1
    return best


def token_cycle(ids: list[int], unit_max: int = 4, min_reps: int = 3) -> tuple[int, int]:
    """token 空间的短周期块 → ``(块长 token 数, 重复次数)``。

    ⚠️ 这是**粒度无关**的循环读数。字符级循环长度天然按 ``bytes_per_token``
    放缩（一个重复 token 展开成多个字节），所以「粗粒度臂循环更长」这句话
    必须在 token 空间复核过才能当证据。
    """
    if not ids:
        return (0, 0)
    n = len(ids)
    best = (0, 0)
    for p in range(1, min(unit_max, n) + 1):
        if p * min_reps > n:
            break
        i = 0
        while i < n - p:
            if ids[i] != ids[i + p]:
                i += 1
                continue
            j = i
            while j < n - p and ids[j] == ids[j + p]:
                j += 1
            block = j + p - i
            reps = block // p
            if reps >= min_reps and block > best[0]:
                best = (block, reps)
            i = j + 1
    return best


def _max_run(s: str, pred) -> int:
    """``s`` 中满足 ``pred`` 的最长连续段的字符数（``pred`` 为单字符谓词）。"""
    best = cur = 0
    for c in s:
        cur = cur + 1 if pred(c) else 0
        if cur > best:
            best = cur
    return best


def longest_repeated_substring_len(s: str) -> int:
    """最长重复子串长度（后缀排序 + 相邻 LCP）。两个以上出现的子串。"""
    n = len(s)
    if n < 2:
        return 0
    sa = sorted(range(n), key=lambda i: s[i:])
    best = 0
    for a, b in zip(sa, sa[1:]):
        k = 0
        while a + k < n and b + k < n and s[a + k] == s[b + k]:
            k += 1
        if k > best:
            best = k
    return best


def ngram_rep(s: str, n: int) -> float:
    """n-gram 重复率 ``1 − 去重数/总数``。样本不足时返回 ``nan``。"""
    if len(s) < n:
        return float("nan")
    grams = [s[i:i + n] for i in range(len(s) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def payload_metrics_at(text: str, gen_ids: list[int] | None = None, *,
                       n_tokens: int = 0, greedy: bool = False) -> dict:
    """一条输出 → 全部度量。``text`` 是**续写部分**（不含提示词）。

    ``gen_ids`` 是生成的 token id 序列；``None`` 时 token 空间度量返回 ``nan``。
    """
    pay = payload(text)
    nc = len(pay)
    nb = len(pay.encode("utf-8"))
    cjk = sum(1 for c in pay if is_cjk(c))
    punct = sum(1 for c in pay if is_punct(c))
    ends = sum(pay.count(ch) for ch in "。！？!?…")
    tail_u, tail_k = tail_repeat_block(pay)
    tail_removed = tail_u * (tail_k - 1)
    cyc, cyc_reps = longest_cycle(pay)
    pcyc, pcyc_reps = longest_cycle(pay, unit_max=6, min_reps=5,
                                    unit_ok=lambda u: all(is_punct(c) for c in u))
    prun = _max_run(pay, is_punct)
    srun = _max_run(pay, str.isspace)
    tcyc, tcyc_reps = token_cycle(gen_ids or [])
    tok_rep = (1.0 - len(set(gen_ids)) / len(gen_ids)) if gen_ids else float("nan")
    lrs = longest_repeated_substring_len(pay)
    cpt = nc / n_tokens if n_tokens else float("nan")
    bpt = nb / n_tokens if n_tokens else float("nan")
    return {
        "greedy": bool(greedy),
        "n_tokens": n_tokens,
        "n_chars_raw": len(text),
        "n_repl": text.count(REPLACEMENT),
        "n_chars": nc,
        "n_bytes": nb,
        "n_cjk": cjk,
        "chars_per_token": cpt,
        "bytes_per_token": bpt,
        # 长度轴：成对给出（原始 / 折叠末尾重复块后）
        "n_chars_eff": nc - tail_removed,
        "tail_unit": tail_u,
        "tail_reps": tail_k,
        "tail_removed": tail_removed,
        "tail_removed_frac": (tail_removed / nc) if nc else float("nan"),
        # 重复轴
        "rep2": ngram_rep(pay, 2),
        "rep3": ngram_rep(pay, 3),
        "rep4": ngram_rep(pay, 4),
        "lrs_chars": lrs,
        "lrs_frac": (lrs / nc) if nc else float("nan"),
        "tok_rep_rate": tok_rep,
        # 退化模式轴（单列）
        "cycle_chars": cyc,
        "cycle_reps": cyc_reps,
        "cycle_frac": (cyc / nc) if nc else float("nan"),
        "punct_cycle_chars": pcyc,
        "punct_cycle_reps": pcyc_reps,
        "punct_cycle_frac": (pcyc / nc) if nc else float("nan"),
        "tok_cycle_tokens": tcyc,
        "tok_cycle_reps": tcyc_reps,
        "punct_run_chars": prun,
        "space_run_chars": srun,
        "space_run_frac": (srun / nc) if nc else float("nan"),
        # 成句性轴（机械代理量，不主张语义）
        "n_end": ends,
        "end_density": (ends / nc) if nc else float("nan"),
        "mean_sent_chars": (nc / ends) if ends else float("nan"),
        "punct_per_cjk": (punct / cjk) if cjk else float("nan"),
        "cjk_ratio": (cjk / nc) if nc else float("nan"),
        "punct_ratio": (punct / nc) if nc else float("nan"),
    }


#: 等字节口径下重算的度量（只有这些受长度上限约束的量才值得重算）。
EQ_KEYS = ("n_chars", "n_cjk", "n_chars_eff", "rep2", "rep3", "rep4",
           "cycle_chars", "punct_cycle_chars", "punct_run_chars", "punct_ratio",
           "punct_per_cjk", "end_density", "mean_sent_chars", "cjk_ratio",
           "n_end", "lrs_chars", "tail_removed", "tail_removed_frac")


def equal_bytes_metrics(text: str, *, eq_bytes: int = EQ_BYTES) -> dict:
    """等字节口径：截到 ``eq_bytes`` 字节后重算 ``EQ_KEYS``，键名加 ``@`` 前缀后缀。

    ⚠️ 这一口径**专门用来反证长度假象**：原始口径下粗粒度臂写出的文本更多，
    任何「每输出」量都会自动偏向它。等字节口径把这份免费材料收走。
    """
    short = truncate_bytes(payload(text), eq_bytes)
    m = payload_metrics_at(short, None, n_tokens=0)
    out = {f"{k}@b{eq_bytes}": m[k] for k in EQ_KEYS}
    out[f"n_bytes@b{eq_bytes}"] = len(short.encode("utf-8"))
    return out


def jaccard3(texts: list[str]) -> list[float]:
    """每条输出 vs **同变体同模式的其余输出** 的字符 3-gram Jaccard 均值。

    给每条输出一个标量，于是多样性也能进 ``pairwise_significance`` 的
    n=样本数检验 —— 变体级单一数字（如全体 unique 比例）没有分布，
    只能描述、不能检验。
    """
    grams = [{t[i:i + 3] for i in range(max(0, len(t) - 2))} for t in texts]
    out = []
    for i, g in enumerate(grams):
        vals = []
        for j, h in enumerate(grams):
            if i == j:
                continue
            union = g | h
            vals.append(len(g & h) / len(union) if union else 0.0)
        out.append(sum(vals) / len(vals) if vals else float("nan"))
    return out


def pooled_summary(texts: list[str]) -> dict:
    """变体级（无分布）多样性读数：仅供描述，不进检验。"""
    grams: Counter = Counter()
    total = 0
    for t in texts:
        p = payload(t)
        for i in range(max(0, len(p) - 2)):
            grams[p[i:i + 3]] += 1
            total += 1
    uniq = len(set(texts))
    first16 = Counter(payload(t)[:16] for t in texts)
    return {
        "distinct3_pooled": (1.0 - len(grams) / total) if total else float("nan"),
        "unique_outputs_frac": (uniq / len(texts)) if texts else float("nan"),
        "first16_mode_share": (max(first16.values()) / len(texts)) if texts else float("nan"),
    }
