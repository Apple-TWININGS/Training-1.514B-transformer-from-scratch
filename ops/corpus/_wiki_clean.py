"""wiki 标记清洗（独立模块，避免嵌套字符串里的转义踩坑）。

2026-11-05 验收实测残留：`{|` 表格 36.4%、`[[` 28.1%、`{{` 7.5%，CJK 占比中位仅 51.2%。
原清洗只处理单层 `{{...}}`，漏了表格 / 嵌套模板 / File 链接 / 语言转换 / ref。
"""
from __future__ import annotations

import re

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")


def cjk_ratio(t: str) -> float:
    """CJK 占比（用于判定清洗后是否为模板垃圾）。"""
    if not t:
        return 0.0
    c = len(CJK.findall(t))
    lat = len(LATIN.findall(t))
    return c / max(c + lat, 1)


#: 表格：从 "{|" 到 "|}" 整块（非贪婪，跨行）
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
#: 单层模板
RE_TPL = re.compile(r"\{\{[^{}]*\}\}")
#: File/Image/Category 类内部链接（整条丢）
RE_FILE = re.compile(
    r"\[\[(?:File|Image|文件|图像|Category|分类)\s*:[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]",
    re.I)
#: 普通内部链接：保留显示文本
RE_WIKILINK = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]")
#: 外部链接
RE_EXTLINK = re.compile(r"\[https?://[^\]\s]+\s*([^\]]*)\]")
#: 成对扩展标签
RE_EXT = re.compile(
    r"<(ref|gallery|math|timeline|score|syntaxhighlight|source|chem|ce)\b[^>]*>"
    r".*?</\1\s*>", re.S | re.I)
RE_SELFCLOSE = re.compile(r"<ref\b[^>]*/>", re.I)
#: 语言转换
RE_LANGCONV = re.compile(r"-\{.*?\}-", re.S)
#: 剩余 HTML
RE_HTML = re.compile(r"<[^>]+>")
#: 表格属性残留行
RE_TABLEROW = re.compile(r"^\s*[|!].*$", re.M)
#: 粗斜体
RE_QUOTE = re.compile(r"'{2,}")
#: 标题号
RE_HEADING = re.compile(r"^=+\s*(.*?)\s*=+$", re.M)


def clean_wiki(txt: str) -> str:
    if not txt:
        return ""
    txt = RE_TABLE.sub(" ", txt)
    #: 嵌套模板：从内向外剥，最多 8 轮防病态嵌套
    for _ in range(8):
        new = RE_TPL.sub(" ", txt)
        if new == txt:
            break
        txt = new
    txt = RE_FILE.sub(" ", txt)
    txt = RE_WIKILINK.sub(r"\1", txt)
    txt = RE_EXTLINK.sub(r"\1", txt)
    txt = RE_EXT.sub(" ", txt)
    txt = RE_SELFCLOSE.sub(" ", txt)
    txt = RE_LANGCONV.sub(" ", txt)
    txt = RE_HTML.sub(" ", txt)
    txt = RE_TABLEROW.sub(" ", txt)
    txt = RE_QUOTE.sub("", txt)
    txt = RE_HEADING.sub(r"\1", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def is_clean(txt: str, min_chars: int = 200, min_cjk: float = 0.45) -> bool:
    """清洗后可用性判定：长度够 + CJK 占比够 + 无残留标记。"""
    if len(txt) < min_chars:
        return False
    if cjk_ratio(txt) < min_cjk:
        return False
    #: 残留率检查（抽样时用；这里对单篇做快速判定）
    for mark in ("{|", "[[", "{{", "}}", "]]", "|}"):
        if txt.count(mark) > 2:
            return False
    return True
