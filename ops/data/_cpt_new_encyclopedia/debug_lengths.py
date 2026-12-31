# -*- coding: utf-8 -*-
import bz2, sys, re
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import wiki_clean_v2 as W

XML = "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2"
WANT = ["哲学", "中華民國", "电影"]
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
    print("\n=====", title, len(raw))
    txt = raw.replace("\r\n", "\n").replace("\r", "\n")
    def p(name, t):
        print("  %-22s len=%7d [[=%4d ]]=%4d braces=%4d <ref=%4d" % (name, len(t), t.count("[["), t.count("]]"), t.count("{{"), t.count("<ref")))
    txt = W.COMMENT_RE.sub(" ", txt); p("comments", txt)
    txt = W._cut_tail(txt); p("cut_tail", txt)
    txt = W.NOWIKI_SELF_RE.sub(" ", W.NOWIKI_PAIR_RE.sub(lambda m: m.group(1), txt)); p("nowiki", txt)
    # templates first
    txt = W._remove_templates(txt); p("templates", txt)
    txt = W._remove_tables(txt); p("tables(balanced)", txt)
    txt = W._strip_ext_pairs(txt); txt = W.BR_RE.sub("\n", txt); p("ext tags", txt)
    txt = W._langconv(txt); p("langconv", txt)
    txt = W._process_links(txt); p("process_links", txt)
    if "[[" in txt:
        idx = txt.find("[["); print("     leftover [[ ctx:", repr(txt[max(0, idx-100):idx+200]))
    txt = W._remove_external_links(txt); p("remove_ext_links", txt)
    txt = W.HEADING_LINE_RE.sub(lambda m: "\n" + m.group(2).strip() + "\n", txt); p("headings", txt)
    txt = W.QUOTE_RE.sub("", txt); p("quotes", txt)
    txt = W.MAGIC_RE.sub(" ", txt); p("magic", txt)
    txt = W.HTML_TAG_RE.sub(" ", txt); p("html_tag", txt)
    if title == "哲学":
        # print a snippet around html tag removals that were large
        print("   sample after html_tag:", repr(txt[:300]))
    txt = W.html.unescape(txt); p("unescape", txt)
    txt = W.BARE_URL_RE.sub(" ", txt); p("bare_url", txt)
    txt = W.TABLEROW_RE.sub("", txt); p("tablerow", txt)
    print("   tail:", repr(txt[-300:]))
