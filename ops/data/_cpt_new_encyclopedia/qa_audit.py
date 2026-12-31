# -*- coding: utf-8 -*-
"""QA audit for encyclopedia QA samples (kept docs): features + 20-item review picks."""
import json, os, re, sys, random, statistics
from collections import Counter

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
BASE = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia"
sys.path.insert(0, BUILD)
import zh_edu_clean as Z

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN_RE = re.compile(r"[A-Za-z]")
URL_RE = re.compile(r"https?://|www\.")
EMPTY_PAREN_RE = re.compile(r"[（(]\s*[）)]|【\s*】|\[\s*\]")
TAIL_WORDS = ["参考文献", "參考文獻", "参考资料", "參考資料", "外部链接", "外部連結", "参见", "參見", "延伸阅读", "延伸閱讀", "注释", "註釋", "脚注", "腳註", "参考来源", "參考來源", "相关条目", "相關條目", "参考书目", "參考書目", "外部链接", "外部連結"]


def q(a, p):
    a = sorted(a); return a[min(len(a) - 1, int(p * (len(a) - 1)))] if a else 0


def doc_feats(t, is_wiki):
    f = {}
    L = len(t)
    cjk = len(CJK_RE.findall(t)); lat = len(LATIN_RE.findall(t))
    ns = sum(1 for c in t if not c.isspace()) or 1
    f["chars"] = L; f["cjk"] = cjk
    f["cjk_ratio"] = round(cjk / max(cjk + lat, 1), 4)
    f["resid_braces"] = t.count("{{") + t.count("}}")
    f["resid_brackets"] = t.count("[[") + t.count("]]")
    f["resid_table"] = t.count("{|") + t.count("|}")
    f["resid_ref"] = len(re.findall(r"<ref\b|</ref\s*>|<references", t, re.I))
    f["resid_cat"] = len(re.findall(r"\[?\s*(?:Category|分类|分類)\s*:", t))
    f["empty_paren"] = len(EMPTY_PAREN_RE.findall(t))
    f["urls"] = len(URL_RE.findall(t))
    f["fffd"] = t.count("\ufffd")
    f["ctrl"] = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", t))
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    f["lines"] = len(lines)
    ll = [len(x) for x in lines] or [0]
    f["mean_line_len"] = round(statistics.mean(ll), 1)
    f["short_line_ratio"] = round(sum(1 for x in ll if x < 20) / max(len(ll), 1), 4)
    dl = [x for x in lines if len(x) >= 12]
    f["dup_line_ratio"] = round((len(dl) - len(set(dl))) / max(len(dl), 1), 4) if len(dl) >= 4 else 0.0
    sents = [x.strip() for x in re.split(r"[。！？!?\n]+", t) if len(x.strip()) >= 12]
    if len(sents) >= 4:
        c = Counter(sents)
        f["dup_sent_ratio"] = round(sum(v - 1 for v in c.values() if v > 1) / len(sents), 4)
    else:
        f["dup_sent_ratio"] = 0.0
    f["ends_terminal"] = int(t.rstrip()[-1:] in "。！？.!?」』）】”…")
    s = re.sub(r"\s+", "", t)
    if len(s) >= 100:
        g = [s[i:i + 8] for i in range(0, len(s) - 7, 3)]
        f["char8_uniq"] = round(len(set(g)) / max(len(g), 1), 4)
    else:
        f["char8_uniq"] = 1.0
    if is_wiki:
        f["ad3"] = len(Z.AD3.findall(t)); f["nav3"] = len(Z.NAV3.findall(t)); f["seo3"] = len(Z.SEO3.findall(t)); f["tmpl"] = len(Z.TMPL.findall(t))
        lines_last = lines[-4:]
        f["ref_tail_hint"] = int(any(any(x.startswith(w) for w in TAIL_WORDS) for x in lines_last))
        f["title_dup_first_line"] = 0
    else:
        f["ad3"] = len(Z.AD3.findall(t)); f["nav3"] = len(Z.NAV3.findall(t)); f["seo3"] = len(Z.SEO3.findall(t)); f["tmpl"] = len(Z.TMPL.findall(t))
    return f


def summarize(name, qa, is_wiki):
    fs = []
    for r in qa:
        t = r["text"]
        f = doc_feats(t, is_wiki)
        f["ntok"] = r.get("ntok", 0)
        f["score"] = r.get("score")
        f["source"] = r.get("source")
        fs.append(f)
    keys = [k for k in fs[0] if k not in ("source", "score")]
    summ = {"n": len(fs), "mean": {}, "p10": {}, "p50": {}, "p90": {}, "max": {}}
    for k in keys:
        a = [f[k] for f in fs if isinstance(f[k], (int, float))]
        summ["mean"][k] = round(statistics.mean(a), 3) if a else None
        summ["p10"][k] = q(a, .1); summ["p50"][k] = q(a, .5); summ["p90"][k] = q(a, .9); summ["max"][k] = max(a) if a else None
    issues = {
        "resid_markup_gt0": sum(1 for f in fs if f["resid_braces"] + f["resid_brackets"] + f["resid_table"] + f["resid_ref"] + f["resid_cat"] > 0),
        "resid_markup_ge5": sum(1 for f in fs if f["resid_braces"] + f["resid_brackets"] + f["resid_table"] + f["resid_ref"] + f["resid_cat"] >= 5),
        "empty_paren_gt0": sum(1 for f in fs if f["empty_paren"] > 0),
        "fffd_gt0": sum(1 for f in fs if f["fffd"] > 0),
        "ctrl_gt0": sum(1 for f in fs if f["ctrl"] > 0),
        "urls_gt0": sum(1 for f in fs if f["urls"] > 0),
        "dup_line_gt0.05": sum(1 for f in fs if f["dup_line_ratio"] > 0.05),
        "dup_sent_gt0.1": sum(1 for f in fs if f["dup_sent_ratio"] > 0.1),
        "cjk_ratio_lt0.5": sum(1 for f in fs if f["cjk_ratio"] < 0.5),
        "chars_lt500": sum(1 for f in fs if f["chars"] < 500),
        "short_line_ratio_gt0.5": sum(1 for f in fs if f["short_line_ratio"] > 0.5),
        "small_uniq8_lt0.5": sum(1 for f in fs if f["char8_uniq"] < 0.5),
        "ends_terminal": sum(1 for f in fs if f["ends_terminal"]),
        "ad3_gt0": sum(1 for f in fs if f["ad3"] > 0),
        "nav3_gt0": sum(1 for f in fs if f["nav3"] > 0),
        "seo3_gt0": sum(1 for f in fs if f["seo3"] > 0),
        "tmpl_gt0": sum(1 for f in fs if f["tmpl"] > 0),
        "ref_tail_hint": sum(1 for f in fs if f.get("ref_tail_hint") == 1),
    }
    if is_wiki:
        issues["has_heading_like_line"] = sum(1 for r in qa if any(len(x) <= 16 and not re.search(r"[。！？，；：.!?]", x) for x in r["text"].split("\n")[1:]))
    out = {"n": len(fs), "summary": summ, "issues": issues}
    if not is_wiki:
        bysrc = Counter(r["source"] for r in qa)
        out["sources"] = dict(bysrc)
        out["score_mean"] = round(statistics.mean([r["score"] for r in qa]), 4)
    return out, fs


def pick20(name, qa, is_wiki, seed=20261221):
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(qa)), min(20, len(qa))))
    picks = []
    for i in idxs:
        r = qa[i]
        t = r["text"]
        body = t.split("\n", 1)[1] if is_wiki and "\n" in t else t
        rec = {"i": i, "title": r.get("title") if is_wiki else None, "id": r.get("id", r.get("idx")),
               "source": r.get("source"), "score": r.get("score"), "ntok": r.get("ntok"), "chars": len(t),
               "excerpt": body[:420].replace("\n", " ⏎ "), "excerpt_head": t[:160].replace("\n", " ⏎ ")}
        picks.append(rec)
    return picks


def main():
    out = {}
    for name, qp, is_wiki in (("zhwiki", BUILD + "/wiki_s2_qa_kept.json", True),
                              ("zh_edu", BUILD + "/edu_s2_qa_kept.json", False)):
        if not os.path.exists(qp):
            print("missing", qp); continue
        qa = json.load(open(qp, encoding="utf-8"))
        summ, fs = summarize(name, qa, is_wiki)
        picks = pick20(name, qa, is_wiki)
        out[name] = {"summary": summ, "picks": picks}
        print("====", name, "n", summ["n"])
        print("issues:", json.dumps(summ["issues"], ensure_ascii=False))
        print("mean:", json.dumps(summ["summary"]["mean"], ensure_ascii=False))
        print("p50:", json.dumps(summ["summary"]["p50"], ensure_ascii=False))
        print("p90:", json.dumps(summ["summary"]["p90"], ensure_ascii=False))
        if "sources" in summ:
            print("sources:", summ["sources"], "score_mean", summ["score_mean"])
        # write per-source verdict file
        json.dump(out[name], open(BASE + "/_qa_" + name + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(out, open(BASE + "/_qa_encyclopedia.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # short digest for report
    for name in out:
        print("\n---- picks", name)
        for p in out[name]["picks"]:
            print(f"[{p['i']}] {p['title'] or ''} ntok={p['ntok']} chars={p['chars']} :: {p['excerpt'][:260]}")


if __name__ == "__main__":
    main()
