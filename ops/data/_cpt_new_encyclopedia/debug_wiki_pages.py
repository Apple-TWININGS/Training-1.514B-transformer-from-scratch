# -*- coding: utf-8 -*-
import bz2, sys, collections, re
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import wiki_clean_v2 as W
import wiki_stage1 as S

XML = "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2"
WANT = {"电影", "中华人民共和国国旗", "哲学", "音乐", "军事学", "信息科学", "力学", "中国历史", "民族 (人类学)",
        "新疆维吾尔自治区", "中医学", "中華民國", "猴头菇", "IEEE 802", "中国计算机科学大事年表", "运算数学"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
found = {}
with bz2.open(XML, "rb") as f:
    for ev, el in ET.iterparse(f, events=("end",)):
        if not el.tag.endswith("}page"):
            continue
        title = el.findtext("{*}title") or ""
        if title in WANT and el.findtext("{*}ns") == "0" and el.find("{*}redirect") is None:
            rev = el.find("{*}revision")
            t_el = rev.find("{*}text") if rev is not None else None
            found[title] = t_el.text if t_el is not None else ""
            print("found", title, "rawlen", len(found[title]))
        el.clear()
        if title == "IEEE 802" or len(found) >= len(WANT):
            break
for title, raw in found.items():
    if not raw: continue
    pre, info = W.clean_raw_to_pre(raw)
    r = S.process_page(("1", "2", title, raw))
    cjk, latin, ratio = W.cjk_stats(pre)
    print("\n====", title, "rawlen", len(raw), "pre_len", len(pre), "list", info["list_lines"], "/", info["nonempty_lines"], "=", info["list_ratio"], "resid", info["markup_resid"], "cjk_ratio", round(ratio, 3), "status", (r[1] if r[0] == "D" else "KEEP"))
    print("   head:", repr(pre[:200]))
    # raw tail / where cut?
    cut = W._cut_tail(raw)
    print("   cut_tail rawlen", len(cut), "removed", len(raw) - len(cut))
    # count list lines & nonempty in raw
    ls = [l for l in pre.split("\n") if l.strip()]
    llen = [len(x) for x in ls]
    print("   lines", len(ls), "short<20", sum(1 for x in llen if x < 20), "long", sum(1 for x in llen if x >= 40), "chars_listish", sum(1 for x in ls if x.startswith(('*','#',';',':'))))
    if title in ("电影", "中华人民共和国国旗", "哲学"):
        print("   PRE:", repr(pre[:1500]))
        print("   RAW_HEAD:", repr(raw[:800]))
