# -*- coding: utf-8 -*-
import bz2, sys, time, collections, json
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import wiki_stage1 as S

XML = "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
cnt = collections.Counter(); examples = collections.defaultdict(list)
n = 0; t0 = time.time()
with bz2.open(XML, "rb") as f:
    for ev, el in ET.iterparse(f, events=("end",)):
        if not el.tag.endswith("}page"):
            continue
        n += 1
        ns = el.findtext("{*}ns")
        if ns != "0":
            cnt["ns_other"] += 1
        else:
            title = el.findtext("{*}title") or ""
            raw = None
            rev = el.find("{*}revision")
            if rev is not None:
                t_el = rev.find("{*}text")
                raw = t_el.text if t_el is not None else None
            redirect = el.find("{*}redirect") is not None
            if redirect:
                cnt["redirect_xml"] += 1
            else:
                r = S.process_page(("", "", title, raw))
                if r[0] == "D":
                    cnt[r[1]] += 1
                    if len(examples[r[1]]) < 5:
                        examples[r[1]].append((title, r[3][:400]))
                else:
                    cnt["KEEP"] += 1
        el.clear()
        if n >= N: break
print("pages", n, "time", round(time.time() - t0, 1), dict(cnt.most_common()))
for k, v in examples.items():
    print("====", k)
    for ti, ex in v:
        print("   ", ti, "|", repr(ex[:250]))
