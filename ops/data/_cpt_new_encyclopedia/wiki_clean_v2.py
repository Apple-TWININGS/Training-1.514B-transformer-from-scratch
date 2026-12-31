# -*- coding: utf-8 -*-
"""zhwiki wikitext cleaner v2 (2026-12-21).

Goals:
  * plain prose with paragraphs / section headings kept as lines
  * templates (nested), tables, refs, file/category links, TOC, magic words,
    external-link URLs, html tags, language-conversion markup removed
  * reference/see-also/external-link tail sections cut off
  * meta / list-dominant / short pages filtered (caller applies filters)

Two products per page:
  pre   : cleaned text BEFORE final punctuation polish (used for dedup hashes,
          kept close to the old `_wiki_clean.clean_wiki` lead style)
  final : polished plain text (used for training tokens)
"""
from __future__ import annotations

import html
import re

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN_RE = re.compile(r"[A-Za-z]")
WS_RE = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
ZERO_WIDTH = "\u200b\u200c\u200d\ufeff\u2060"

COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# paired extension tags: content dropped (math/code/formula blocks etc.)
EXT_OPEN_RE = re.compile(
    r"<(ref|references|gallery|math|timeline|score|syntaxhighlight|source|chem|ce|mapframe|maplink|"
    r"imagemap|templatedata|templatestyles|graph|hiero|indicator|inputbox|categorytree|toc)\b[^>]*?(/?)>",
    re.I)
EXT_CLOSE_PAT = {
    "ref": re.compile(r"</\s*ref\s*>", re.I),
    "references": re.compile(r"</\s*references\s*>", re.I),
    "gallery": re.compile(r"</\s*gallery\s*>", re.I),
    "math": re.compile(r"</\s*math\s*>", re.I),
    "timeline": re.compile(r"</\s*timeline\s*>", re.I),
    "score": re.compile(r"</\s*score\s*>", re.I),
    "syntaxhighlight": re.compile(r"</\s*syntaxhighlight\s*>", re.I),
    "source": re.compile(r"</\s*source\s*>", re.I),
    "chem": re.compile(r"</\s*chem\s*>", re.I),
    "ce": re.compile(r"</\s*ce\s*>", re.I),
    "mapframe": re.compile(r"</\s*mapframe\s*>", re.I),
    "maplink": re.compile(r"</\s*maplink\s*>", re.I),
    "imagemap": re.compile(r"</\s*imagemap\s*>", re.I),
    "templatedata": re.compile(r"</\s*templatedata\s*>", re.I),
    "templatestyles": re.compile(r"</\s*templatestyles\s*>", re.I),
    "graph": re.compile(r"</\s*graph\s*>", re.I),
    "hiero": re.compile(r"</\s*hiero\s*>", re.I),
    "indicator": re.compile(r"</\s*indicator\s*>", re.I),
    "inputbox": re.compile(r"</\s*inputbox\s*>", re.I),
    "categorytree": re.compile(r"</\s*categorytree\s*>", re.I),
    "toc": re.compile(r"</\s*toc\s*>", re.I),
}
EXT_MAX_SPAN = 6000
NOWIKI_PAIR_RE = re.compile(r"<nowiki\s*>(.*?)</nowiki\s*>", re.S | re.I)
NOWIKI_SELF_RE = re.compile(r"</?nowiki\s*/?>", re.I)
BR_RE = re.compile(r"<br\s*/?>", re.I)
TEMPLATE_INNER_RE = re.compile(r"\{\{[^{}]*\}\}")
TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
LANGCONV_RE = re.compile(r"-\{(.*?)\}-", re.S)
HEADING_LINE_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.M)
QUOTE_RE = re.compile(r"'{2,}")
MAGIC_RE = re.compile(r"__[A-Z][A-Z0-9_]*__")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,15}(?:\s[^<>]{0,300})?/?>")
TABLEROW_RE = re.compile(r"^\s*[|!].*$", re.M)
LIST_PREFIX_RE = re.compile(r"^\s*[*#;:]+")
BARE_URL_RE = re.compile(r"https?://[^\s<>\"'（）()【】\[\]{}，。；、]+")
LINK_PREFIX_DROP_RE = re.compile(
    r"^\s*:?\s*(?:file|image|文件|檔案|图像|圖像|media|mediawiki|"
    r"分类|分類|category|commons|wikt|wikipedia|wp|help|portal|template|模板|"
    r"user|用户|用戶|special|特殊|draft|草稿|talk|讨论|討論|module|模块|模組|"
    r"s|q|n|b|v|voy|species|w|d|m|mw|phab|gerrit|toolforge|toomany|"
    r"en|ja|zh-yue|de|fr|ru|es|ko|it|pt|nl|pl|sv|uk|vi|th|ar|fa|id|tr|he|el|cs|ro|hu|fi|da|no|simple|"
    r"zh|zh-cn|zh-tw|zh-hk|zh-mo|zh-sg|zh-my|zh-min-nan|nan|yue|wuu|gan|hak|hsn|cdo|czo|cjy|cmn|"
    r"lzh|nan|be|bg|ca|et|eu|hr|lt|lv|sk|sl|sr|sh|ka|hy|az|kk|ky|uz|mn|ne|hi|bn|ta|te|ml|mr|gu|pa|ur|si|my|km|lo|"
    r"bo|dz|ug|ky|mg|sw|am|ha|yo|ig|zu|xh|af|sq|bs|mk|is|ga|gd|cy|br|oc|eu|la|eo|vo|io|ia|ie|"
    r"commons|meta|incubator|outreach|foundation|wikidata|wikinews|wikiquote|wikisource|wiktionary|wikiversity|wikivoyage|wikibooks|wikispecies|wikimedia|wmf|"
    r"category|file|image|template|help|wikipedia|portal|module|special|user|draft|talk|mediawiki)\s*:",
    re.I)

# headings that mark the start of the trailing apparatus (stop at first hit)
TAIL_WORDS_EXACT = {
    "参考", "參考", "参见", "參見", "另见", "另見", "引用", "来源", "來源", "注释", "註釋", "註解",
    "脚注", "腳註", "书目", "書目", "注释", "注釋", "注", "註", "文献", "文獻", "参考书目", "參考書目",
    "参考来源", "參考來源", "参考资料", "參考資料", "参考文献", "參考文獻", "外部链接", "外部連結",
    "外部鏈接", "延伸阅读", "延伸閱讀", "相关条目", "相關條目", "相关词条", "相關詞條", "导航", "導航",
    "参考链接", "參考連結", "相关链接", "相關連結", "外部资源", "外部資源", "参考阅读", "參考閱讀",
    "参考资料和注释", "註釋及參考資料", "注释和参考资料", "參考文獻及註釋", "参考来源链接",
}
TAIL_WORDS_PREFIX = [
    "参考文献", "參考文獻", "参考资料", "參考資料", "参考来源", "參考來源", "参考书目", "參考書目",
    "外部链接", "外部連結", "外部鏈接", "延伸阅读", "延伸閱讀", "扩展阅读", "擴展閱讀",
    "相关条目", "相關條目", "相关词条", "相關詞條", "参考链接", "參考連結", "相关链接", "相關連結",
    "外部资源", "外部資源", "参考阅读", "參考閱讀", "参考来源", "參考來源", "引用文献", "引用文獻",
    "引用来源", "引用來源", "注释与参考", "註釋與參考", "参考文献及", "參考文獻及", "参考文献与",
    "參考文獻與", "参考文献和", "參考文獻和", "参考资料及", "參考資料及", "参考资料与", "參考資料與",
    "注释及参考", "註釋及參考", "注释和参考", "註釋和參考", "参考及外部", "參考及外部",
]
DISAMBIG_RAW_RE = re.compile(
    r"\{\{\s*(?:disambig|disambiguation|dab|消歧义|消歧義|dmbox|disambig-bio|geodis|hn|roaddis|\u6d88\u6b67\u7fa9)\b",
    re.I)


def is_tail_heading(h: str) -> bool:
    h = re.sub(r"\s+", "", h).strip("：:。.!！?？")
    if h in TAIL_WORDS_EXACT:
        return True
    for w in TAIL_WORDS_PREFIX:
        if h.startswith(w) and len(h) <= len(w) + 12:
            return True
    return False


def _cut_tail(raw: str) -> str:
    """Cut raw wikitext at the first trailing-apparatus heading."""
    for m in HEADING_LINE_RE.finditer(raw):
        h = m.group(2)
        h = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", h)
        h = re.sub(r"\{\{[^{}]*\}\}", "", h)
        h = re.sub(r"'{2,}", "", h)
        h = re.sub(r"<[^>]+>", "", h)
        if is_tail_heading(h):
            return raw[:m.start()]
    return raw


def _strip_nested(text: str, open_s: str, close_s: str) -> str:
    """Remove balanced (possibly nested) open..close spans.

    If an open marker has no matching close, only the marker itself is removed
    (content is kept) so one malformed template cannot swallow the article.
    """
    out = []
    i = 0
    n = len(text)
    ol, cl = len(open_s), len(close_s)
    while i < n:
        k = text.find(open_s, i)
        if k < 0:
            out.append(text[i:])
            break
        out.append(text[i:k])
        depth = 1
        j = k + ol
        closed = False
        while j < n:
            no = text.find(open_s, j)
            nc = text.find(close_s, j)
            if nc < 0:
                break
            if no >= 0 and no < nc:
                depth += 1
                j = no + ol
            else:
                depth -= 1
                j = nc + cl
                if depth == 0:
                    closed = True
                    break
        if closed:
            out.append(" ")
            i = j
        else:
            # unclosed: drop the open marker only, keep following text
            out.append(" ")
            i = k + ol
    return "".join(out)


def _remove_templates(text: str) -> str:
    # innermost-first fast loop; leftovers of malformed templates are just markers
    for _ in range(20):
        new = TEMPLATE_INNER_RE.sub(" ", text)
        if new == text:
            break
        text = new
    if "{{" in text:
        # balanced leftovers (deeply nested / table-broken) are removed safely;
        # unclosed markers are dropped alone without swallowing following text
        text = _strip_nested(text, "{{", "}}")
    if "{{" in text:
        text = text.replace("{{", " ")
    if "}}" in text:
        text = text.replace("}}", " ")
    return text


def _remove_tables(text: str) -> str:
    text = _strip_nested(text, "{|", "|}")
    if "{|" in text:
        text = text.replace("{|", " ")
    if "|}" in text:
        text = text.replace("|}", " ")
    return text


def _strip_ext_pairs(text: str) -> str:
    """Drop extension tags with a length-bounded pair scan (no runaway span)."""
    out = []
    i = 0
    while True:
        m = EXT_OPEN_RE.search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i:m.start()])
        tag = m.group(1).lower()
        if m.group(2) == "/":
            i = m.end()
            out.append(" ")
            continue
        cm = EXT_CLOSE_PAT[tag].search(text, m.end())
        if cm is not None and cm.start() - m.end() <= EXT_MAX_SPAN:
            i = cm.end()
        else:
            i = m.end()
        out.append(" ")
    return "".join(out)


def _langconv(text: str) -> str:
    def repl(m):
        s = m.group(1).strip()
        if not s:
            return ""
        # flags like H| / T| / zh| / -
        parts = [p for p in s.split("|") if p.strip() not in ("H", "T", "-", "zh", "zh-hans", "zh-hant")]
        s2 = "|".join(parts) if parts else s
        if ":" in s2 and ";" in s2:
            # variant map zh-hans:...;zh-hant:...
            cands = {}
            for seg in s2.split(";"):
                if ":" in seg:
                    k, v = seg.split(":", 1)
                    cands[k.strip().lower()] = v.strip()
            for key in ("zh-hans", "zh-cn", "zh-sg", "zh-my", "zh"):
                if cands.get(key):
                    return cands[key]
            return next(iter(cands.values()), "")
        if "|" in s2:
            return s2.split("|")[0]
        return s2
    for _ in range(3):
        new = LANGCONV_RE.sub(repl, text)
        if new == text:
            break
        text = new
    return text


def _split_top(s: str, sep: str = "|"):
    """Split on sep that is not inside nested [[...]] / {...}."""
    out, buf, i, n = [], [], 0, len(s)
    dep_l = dep_t = 0
    while i < n:
        if s.startswith("[[", i):
            dep_l += 1; buf.append("[["); i += 2; continue
        if s.startswith("]]", i) and dep_l:
            dep_l -= 1; buf.append("]]"); i += 2; continue
        if s.startswith("{{", i):
            dep_t += 1; buf.append("{{"); i += 2; continue
        if s.startswith("}}", i) and dep_t:
            dep_t -= 1; buf.append("}}"); i += 2; continue
        c = s[i]
        if c == sep and dep_l == 0 and dep_t == 0:
            out.append("".join(buf)); buf = []; i += 1; continue
        buf.append(c); i += 1
    out.append("".join(buf))
    return out


def _wikilink_to_text(inner: str) -> str:
    parts = _split_top(inner, "|")
    target = parts[0].strip()
    if LINK_PREFIX_DROP_RE.match(target):
        return " "
    if len(parts) > 1:
        label = parts[-1].strip()
        return label if label else " "
    t = target.split("#", 1)[0].strip()
    if t.startswith(":"):
        t = t[1:].strip()
    if not t:
        # [[#section]] -> drop
        return " "
    return t


def _process_links(text: str) -> str:
    """Replace top-level [[...]] (balanced) by display text; drop File/Category/etc."""
    for _ in range(3):
        if "[[" not in text:
            break
        out = []
        i = 0
        n = len(text)
        changed = False
        while i < n:
            k = text.find("[[", i)
            if k < 0:
                out.append(text[i:]); break
            out.append(text[i:k])
            # find matching ]]
            depth = 1
            j = k + 2
            while j < n and depth > 0:
                no = text.find("[[", j)
                nc = text.find("]]", j)
                if nc < 0:
                    j = n; break
                if no >= 0 and no < nc:
                    depth += 1; j = no + 2
                else:
                    depth -= 1; j = nc + 2
            if depth > 0:
                # unbalanced: drop rest
                changed = True
                break
            inner = text[k + 2:j - 2]
            out.append(" " + _wikilink_to_text(inner) + " ")
            changed = True
            i = j
        text = "".join(out)
        if not changed:
            break
    return text


def _remove_external_links(text: str) -> str:
    # [http://... label] / [//... label] / [https://...]
    out = []
    i = 0
    n = len(text)
    while i < n:
        k = text.find("[", i)
        if k < 0:
            out.append(text[i:]); break
        # not a wikilink (handled earlier) and not [[
        if text.startswith("[[", k):
            out.append(text[i:k + 2]); i = k + 2; continue
        j = text.find("]", k + 1)
        if j < 0:
            out.append(text[i:]); break
        inner = text[k + 1:j]
        s = inner.lstrip()
        if s.startswith(("http://", "https://", "//", "ftp://")):
            # label is text after first whitespace
            sp = len(inner) - len(s)
            parts = s.split(None, 1)
            if len(parts) > 1:
                out.append(text[i:k] + " " + parts[1].strip() + " ")
            else:
                out.append(text[i:k] + " ")
            i = j + 1
            continue
        out.append(text[i:k + 1]); i = k + 1
    return "".join(out)


def clean_raw_to_pre(raw: str):
    """Return (pre_clean_text, info dict) for a raw wikitext body (no title)."""
    info = {}
    txt = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw_len = len(txt)
    info["raw_len"] = raw_len
    txt = COMMENT_RE.sub(" ", txt)
    txt = _cut_tail(txt)
    txt = NOWIKI_PAIR_RE.sub(lambda m: m.group(1), txt)
    txt = NOWIKI_SELF_RE.sub(" ", txt)
    # templates first: table closers (`|}`) inside templates must not unbalance them
    txt = _remove_templates(txt)
    txt = _remove_tables(txt)
    txt = _strip_ext_pairs(txt)
    txt = BR_RE.sub("\n", txt)
    txt = _langconv(txt)
    txt = _process_links(txt)
    txt = _remove_external_links(txt)
    txt = HEADING_LINE_RE.sub(lambda m: "\n" + m.group(2).strip() + "\n", txt)
    txt = QUOTE_RE.sub("", txt)
    txt = MAGIC_RE.sub(" ", txt)
    txt = HTML_TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    txt = BARE_URL_RE.sub(" ", txt)
    txt = TABLEROW_RE.sub("", txt)
    for z in ZERO_WIDTH:
        txt = txt.replace(z, "")
    # residual markup
    resid = sum(txt.count(x) for x in ("{{", "}}", "[[", "]]", "{|", "|}"))
    info["markup_resid"] = resid
    for x in ("{{", "}}", "[[", "]]", "{|", "|}"):
        txt = txt.replace(x, " ")

    # line level
    lines = []
    list_lines = 0
    list_chars = 0
    nonempty = 0
    for ln in txt.split("\n"):
        ln = ln.replace("\u00a0", " ").strip()
        if not ln:
            continue
        m = LIST_PREFIX_RE.match(ln)
        if m:
            list_lines += 1
            ln = ln[m.end():].strip()
            if not ln:
                continue
            list_chars += len(ln)
        # drop lines that are just horizontal rule / punctuation
        if re.fullmatch(r"[-—–=~*#·•\.。,，、;；:：\s]+", ln):
            continue
        # drop residual heading-like eq lines
        if re.fullmatch(r"={1,6}.*={1,6}", ln):
            ln = ln.strip("=").strip()
            if not ln:
                continue
        # drop bare category / interlanguage / defaultsort leftovers
        if re.match(r"^(?:Category|CATEGORY|分类|分類|DEFAULTSORT|Defaultsort|defaultsort)\s*:", ln):
            continue
        lines.append(ln)
        nonempty += 1
    info["list_lines"] = list_lines
    info["list_chars"] = list_chars
    info["nonempty_lines"] = max(nonempty, 1)
    info["list_ratio"] = round(list_lines / max(nonempty, 1), 4)

    text = "\n".join(lines)
    text = WS_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # drop leading/trailing junk
    info["pre_len"] = len(text)
    info["prose_chars"] = max(0, len(text) - list_chars)
    return text, info


PUNCT_LEFT = "（【《「『“([{"
PUNCT_RIGHT = "，。；：！？、）】》」』”)]}%‰℃"
_CJK_CH = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK_PUNCH = "，。；：！？、）】》」』”（【《「『“"
_SP = " \t\u00a0\u3000"
_SP_AFTER = re.compile("(?<=[" + _CJK_CH + _CJK_PUNCH + "])[" + _SP + "]+")
_SP_BEFORE = re.compile("[" + _SP + "]+(?=[" + _CJK_CH + _CJK_PUNCH + "])")


def polish_text(pre: str) -> str:
    t = pre
    # empty / punctuation-only parentheses or brackets (left by removed images/templates/links)
    t = re.sub(r"[（(][\s，,、;；/／·•\-—.。:：]*[）)]", "", t)
    t = re.sub(r"[【\[]\s*[】\]]", "", t)
    t = re.sub(r"《\s*》|〈\s*〉|「\s*」|『\s*』", "", t)
    # remove spaces adjacent to CJK chars/punctuation (left by removed links/templates)
    t = _SP_AFTER.sub("", t)
    t = _SP_BEFORE.sub("", t)
    t = re.sub(r"([，。；：！？、])\1+", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t


def cjk_stats(text: str):
    cjk = len(CJK_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    return cjk, latin, cjk / max(cjk + latin, 1)


def lead_fingerprint(pre: str, k: int = 64) -> str:
    """First k CJK/alnum characters of the cleaned body (punctuation/space removed)."""
    s = re.sub(r"[^0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", "", pre[:800])
    return s[:k]
