# -*- coding: utf-8 -*-
import bz2, sys, re
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import wiki_clean_v2 as W

XML = "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2"
WANT = ["电影", "中华人民共和国国旗", "哲学", "运算数学", "中華民國", "新疆维吾尔自治区", "中医学", "力学"]
found = {}
with bz2.open(XML, "rb") as f:
    for ev, el in ET.iterparse(f, events=("end",)):
        if not el.tag.endswith("}page"):
            continue
        title = el.findtext("{*}title") or ""
        if title in WANT and el.findtext("{*}ns") == "0" and el.find("{*}redirect") is None:
            rev = el.find("{*}revision"); t_el = rev.find("{*}text")
            found[title] = t_el.text or ""
            if len(found) == len(WANT): break
        el.clear()

for title, raw in found.items():
    print("\n===============", title, "rawlen", len(raw))
    txt = raw.replace("\r\n", "\n").replace("\r", "\n")
    txt = W.COMMENT_RE.sub(" ", txt)
    # replicate cut_tail with debug
    for m in W.HEADING_LINE_RE.finditer(txt):
        h = m.group(2)
        h2 = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", h)
        h2 = re.sub(r"\{\{[^{}]*\}\}", "", h2)
        h2 = re.sub(r"'{2,}", "", h2)
        h2 = re.sub(r"<[^>]+>", "", h2)
        if W.is_tail_heading(h2):
            print("  CUT at heading", repr(h)[:120], "->", repr(h2), "pos", m.start(), "of", len(txt))
            break
    x = W._cut_tail(txt)
    print(" after cut_tail len", len(x))
    for name, fn in [("nowiki", lambda s: W.NOWIKI_SELF_RE.sub(" ", W.NOWIKI_PAIR_RE.sub(lambda m: m.group(1), s))),
                     ("tables", W._remove_tables)]:
        x = fn(x); print(f" after {name}: len {len(x)} braces {x.count('{{')} {x.count('}}')} brackets {x.count('[[')} {x.count(']]')}")
    # template loop manually
    for i in range(12):
        new = W.TEMPLATE_INNER_RE.sub(" ", x)
        if new == x:
            print("   template loop converged at iter", i)
            break
        x = new
    print(" after template loop: len", len(x), "remaining {{", x.count("{{"), "}}", x.count("}}"))
    if x.count("{{"):
        idx = x.find("{{")
        print("   first leftover {{ context:", repr(x[max(0, idx-150):idx+250]))
    x2 = W._strip_nested(x, "{{", "}}") if "{{" in x else x
    print(" after strip_nested: len", len(x2), "removed", len(x) - len(x2))
    x3 = W.EXT_PAIR_RE.sub(" ", x2); x3 = W.EXT_SELF_RE.sub(" ", x3); x3 = W.BR_RE.sub("\n", x3)
    x3 = W._langconv(x3); x3 = W._process_links(x3); x3 = W._remove_external_links(x3)
    x3 = W.HEADING_LINE_RE.sub(lambda m: "\n" + m.group(2).strip() + "\n", x3)
    x3 = W.QUOTE_RE.sub("", x3); x3 = W.MAGIC_RE.sub(" ", x3); x3 = W.HTML_TAG_RE.sub(" ", x3)
    x3 = W.html.unescape(x3); x3 = W.BARE_URL_RE.sub(" ", x3); x3 = W.TABLEROW_RE.sub("", x3)
    print(" after link/ext/html: len", len(x3), "resid",
          {k: x3.count(k) for k in ("{{", "}}", "[[", "]]", "{|", "|}", "<ref")})
    if title in ("中华人民共和国国旗", "运算数学"):
        print("   x3 sample:", repr(x3[:500]))
        print("   x3 tail:", repr(x3[-500:]))
