# -*- coding: utf-8 -*-
"""「这段回答是不是胡言乱语」—— 一份判据，三处共用。

为什么要单独一个模块：对话墙、群聊、补课数据三条路都会碰到同一件事 ——
小模型时不时吐出一串**看起来像中文、其实没有意义**的东西（解码残片、号码刷屏、
同句反复）。这种东西：

- 贴到墙上只会让人以为「模型坏了」；
- 存进文档是噪声，过几天没人能判断它当时是真的说了这句还是解码坏了；
- 当训练数据更糟（会教它继续这么说话）。

判据（任一条命中即算胡言乱语）：

    1. 显式残片     `___` `_-**` `^{` `}{` 这类
    2. 原地复读     ≥48 字：某段 40/32/24 字**原样出现两次**（与 `bench_judge` 同一把尺）
                    12–47 字：某段 4–8 字**紧接着重复一遍**（`好。好。好。…`）
    3. 号码刷屏     `打 120` / `打 123` 这类出现 ≥3 次
    4. 符号比例     `{}[]<>|\\~^` 占比 > 8% 且长度 > 12
    5. 极短无实义   长度 ≤3 且不含汉字

⚠️ 只判"是不是乱码"，不判"答得对不对" —— 答错但通顺的句子**必须留档**，
那是补课最有用的原料。

⚠️ 重复判据**不能用「3-gram 出现 ≥3 次」**：实测把它套在真答案上，
1036 条落盘回答里 352 条被误杀（`**食材`、`，需要` 这类三字在长答里天然反复），
误杀率 34%。所以只认**原样重复整段**。误杀比漏杀贵。
"""
from __future__ import annotations

import collections
import re

GARBLE_PATS = ("___", "_-**", "_***", "***_", "^^^", "]_[", "}|{")
#: ⚠️ `}{` 与 `^{` **不能**进这张表：LaTeX 里 `\frac{分子}{分母}`、`3^{2}` 天天出现，
#: 实测把 qwen 十几条**算对了**的分数题判成「解码残片」。
_SYM = set("{}[]<>|\\~^")
_PHONE = re.compile(r"(?:打|拨|叫)\s*\d{2,4}")
_HAN = re.compile(r"[\u4e00-\u9fff]")
_LATIN = re.compile(r"[A-Za-z0-9]")
#: 带公式的回答（`$…$` / `\frac` / `\div`）不像乱码那样去量符号比例。
_LATEX = re.compile(r"\$[^$\n]{1,80}\$|\\[A-Za-z]{2,}")
#: `<answer>` `</answer>` `</s>` 这类**成对标签**是答案自带的壳，不是乱码；
#: 量符号比例前先剥掉，否则「`<answer> 北京 </answer>`」会被当成符号刷屏（实测误杀 51 条）。
_TAG = re.compile(r"</?[A-Za-z][^>\n]{0,24}>")


def _long_loop(flat: str) -> bool:
    """≥48 字：某段 40/32/24 字在文中出现两次 —— 与 `bench_judge` 的「原地复读」同一把尺。"""
    for k in (40, 32, 24):
        if len(flat) < 2 * k:
            continue
        seen = collections.Counter(flat[i:i + k] for i in range(len(flat) - k + 1))
        if seen and seen.most_common(1)[0][1] >= 2:
            return True
    return False


def _short_loop(flat: str) -> bool:
    """12–47 字：某段 4–8 字**紧接着**又重复一遍（`好。好。好。…`）。"""
    n = len(flat)
    for k in range(4, min(9, n // 2 + 1)):
        for i in range(n - 2 * k + 1):
            if flat[i:i + k] == flat[i + k:i + 2 * k]:
                return True
    return False


def is_gibberish(text: str) -> tuple[bool, str]:
    """返回 `(是不是胡言乱语, 理由)`；理由给人看，方便在页面上标注。"""
    body = str(text or "").strip()
    if not body:
        return True, "空"
    if any(p in body for p in GARBLE_PATS):
        return True, "解码残片"
    flat = re.sub(r"\s+", "", body)
    if len(flat) >= 48:
        if _long_loop(flat):
            return True, "同句反复"
    elif len(flat) >= 12:
        if _short_loop(flat):
            return True, "同句反复"
    if len(_PHONE.findall(body)) >= 3:
        return True, "号码刷屏"
    bare = _TAG.sub("", body).strip()
    #: JSON 工具调用本来就长这样（`{"tool":"none","args":{}}`），不能按"符号太多"算乱码。
    structured = bare[:1] in "{[" or bare[:3] == "```"
    syms = sum(1 for c in bare if c in _SYM)
    if len(bare) > 12 and not structured and not _LATEX.search(bare) and syms / len(bare) > 0.08:
        return True, "符号过多"
    if len(flat) <= 3 and not _HAN.search(flat) and not _LATIN.search(flat):
        return True, "太短无实义"
    return False, ""
