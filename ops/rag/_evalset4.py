"""RAG 评测集 v4：用词性标注只收**名词性术语**。

前三版的问题
------------
v1 用章节标题 → 金标是目录行（出题污染）
v2 用 `X是Y` 不过滤 → 抽出「它保证的」「为什么」
v3 加虚词黑名单 → 还是抽出「也就」「特别」「如果」「尤其」（连词）

这一版
------
用 `jieba.posseg` 判术语词性：只接受 n/nz/nrt/eng/vn 开头（名词性），
并且多字词、频次 ≥3、不含虚词。这样 `也就是说`（也就=连词）、`如果是`（如果=连词）
会在词性这一步被拒掉。
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import defaultdict

import jieba.posseg as pseg

WORK = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\rag\_data")
BAD_HEAD = re.compile(r"目录|前言|序言|索引|参考文献|附录|致谢|封面|版权|译者|习题")
BAD_TERM = re.compile(r"[的了吗呢是这那它为所而且但若是把被和与或]")
DEF = re.compile(r"^(?:所谓)?([\u4e00-\u9fff]{2,8})(?:是指|是一种|是|指|即|称为|定义为)(.{12,120})")
OK_POS = ("n", "nz", "nrt", "nr", "ns", "nt", "eng", "vn", "an")
STOP = {"什么", "这种", "一种", "这个", "那个", "问题", "时候", "东西", "地方", "意思",
        "也就", "特别", "如果", "尤其", "即使", "首先", "其次", "另外", "同时", "因此",
        "所以", "但是", "然而", "而且", "并且", "或者", "以及", "其实", "确实", "当然"}


def noun_like(term: str) -> bool:
    if term in STOP or BAD_TERM.search(term):
        return False
    tags = list(pseg.cut(term))
    if not tags:
        return False
    for _w, flag in tags:
        if not flag.startswith(OK_POS):
            return False
    return len(term) >= 2


def main():
    d = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    chunks = d["chunks"]

    freq: dict[str, int] = defaultdict(int)
    cand = []
    for c in chunks:
        head = c["heading"].split(" > ")[-1].strip()
        if BAD_HEAD.search(c["heading"]) or re.fullmatch(r"[\d.\s、]+", head):
            continue
        if len(c["text"]) < 150:
            continue
        for sent in re.split(r"[。！？；]", c["text"]):
            s = sent.strip()
            if not (20 <= len(s) <= 150):
                continue
            m = DEF.match(s)
            if not m:
                continue
            term = m.group(1).strip()
            freq[term] += 1
            cand.append({"term": term, "gold": s + "。", "heading": c["heading"],
                         "source": c["source"]})
            break

    real = [x for x in cand if freq[x["term"]] >= 2 and noun_like(x["term"])]
    print(f"定义句 {len(cand)} · 频次≥2 {sum(1 for x in cand if freq[x['term']]>=2)} · "
          f"词性过滤后 {len(real)}（{len({x['term'] for x in real})} 个术语）")

    seen, items = set(), []
    for x in sorted(real, key=lambda y: -freq[y["term"]]):
        if x["term"] in seen:
            continue
        seen.add(x["term"])
        items.append({"q": f"什么是{x['term']}？", "gold": x["gold"], "answerable": True,
                      "term": x["term"], "freq": freq[x["term"]],
                      "chunk_source": x["source"], "chunk_heading": x["heading"]})
        if len(items) >= 30:
            break

    by_src: dict[str, list] = defaultdict(list)
    for x in real:
        by_src[x["source"]].append(x)
    agg = 0
    for src, xs in by_src.items():
        ts = [x for x in xs if x["term"] in seen]
        if len({x["term"] for x in ts}) < 2 or agg >= 2:
            continue
        items.append({"q": f"{ts[0]['term']}和{ts[1]['term']}分别是什么？",
                      "gold": ts[0]["gold"], "gold2": ts[1]["gold"], "answerable": True,
                      "term": f"{ts[0]['term']}/{ts[1]['term']}", "freq": 0,
                      "chunk_source": src, "chunk_heading": ts[0]["heading"]})
        agg += 1

    for q in ["2026 年诺贝尔物理学奖授予了谁？", "北京地铁 19 号线一共有多少座车站？",
              "《山海经》里记载了多少座山？", "国际空间站当前在轨的宇航员有几位？",
              "比亚迪 2025 年第三季度的营收是多少？", "《永乐大典》现存多少册？",
              "土星环的厚度大约是多少公里？", "中国人民银行 2026 年 10 月的 LPR 是多少？",
              "利物浦足球俱乐部上一场主场比赛的比分是多少？", "人类基因组里有多少个编码基因？"]:
        items.append({"q": q, "gold": None, "answerable": False, "term": None, "freq": 0,
                      "chunk_source": None, "chunk_heading": None})

    (WORK / "evalset40.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    n_a = sum(1 for x in items if x["answerable"])
    print(f"写出 evalset40.json · 可答 {n_a}（聚合 {agg}）· 不可答 {len(items)-n_a}\n")
    print("题目样例：")
    for x in items[:10]:
        gold = (x["gold"] or "（不可答）")[:74]
        print(f"   [{x['freq']:3d}] {x['q']}")
        print(f"         {gold}")


if __name__ == "__main__":
    main()
