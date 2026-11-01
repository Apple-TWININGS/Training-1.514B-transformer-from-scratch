"""重做 RAG 评测集的出题逻辑（第 3 版）：术语必须是"真术语"。

前两版的错误
------------
v1 用章节标题出题 → 金标是目录行，25/30 未命中（出题污染，不是检索差）。
v2 用 `X是Y` 出题但不过滤 → 抽出「它保证的」「所以最后那层保障」「为什么」这类假术语。

这一版的硬约束
--------------
① 术语形态：2–8 个中文字，不含虚词（的了吗呢是这那它为所而且但等）
② 术语频次：在整个语料里出现在 ≥3 个不同块（真术语才会反复出现）
③ 题干 = `什么是X？`，金标 = 定义句原文（能通过 `gold in chunk` 回溯）
④ 额外 2 道聚合题（同文档两个术语）
⑤ 10 道不可答（语料里确实没有的时事数字）
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import defaultdict

WORK = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\rag\_data")
BAD_HEAD = re.compile(r"目录|前言|序言|索引|参考文献|附录|致谢|封面|版权|译者|习题")
BAD_TERM = re.compile(r"[的了吗呢是这那它为所而且但若是把被和与或]")
DEF = re.compile(r"^(?:所谓)?([\u4e00-\u9fff]{2,8})(?:是|指|即|称为|定义为)(.{12,120})")
STOP = {"什么", "这种", "一种", "这个", "那个", "问题", "时候", "东西", "地方", "意思"}


def main():
    d = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    chunks = d["chunks"]

    #: 术语 → 出现的块数
    freq: dict[str, int] = defaultdict(int)
    cand = []
    for ci, c in enumerate(chunks):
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
            if BAD_TERM.search(term) or term in STOP:
                continue
            freq[term] += 1
            cand.append({"term": term, "gold": s + "。", "heading": c["heading"],
                         "source": c["source"], "ci": ci})
            break

    real = [x for x in cand if freq[x["term"]] >= 3]
    print(f"定义句 {len(cand)} 条 → 高频真术语 {len(real)} 条 "
          f"（{len({x['term'] for x in real})} 个不同术语）")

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

    #: 聚合题：同源文档里两个真术语
    by_src: dict[str, list] = defaultdict(list)
    for x in real:
        by_src[x["source"]].append(x)
    agg = 0
    for src, xs in by_src.items():
        terms = [x for x in xs if x["term"] in seen]
        if len({x["term"] for x in terms}) < 2 or agg >= 2:
            continue
        a, b = terms[0], terms[1]
        items.append({"q": f"{a['term']}和{b['term']}分别是什么？",
                      "gold": a["gold"], "gold2": b["gold"], "answerable": True,
                      "term": f"{a['term']}/{b['term']}", "freq": 0,
                      "chunk_source": src, "chunk_heading": a["heading"]})
        agg += 1

    for q in ["2026 年诺贝尔物理学奖授予了谁？", "北京地铁 19 号线一共有多少座车站？",
              "《山海经》里记载了多少座山？", "国际空间站当前在轨的宇航员有几位？",
              "比亚迪 2025 年第三季度的营收是多少？", "《永乐大典》现存多少册？",
              "土星环的厚度大约是多少公里？", "中国人民银行 2026 年 10 月的 LPR 是多少？",
              "利物浦足球俱乐部上一场主场比赛的比分是多少？", "人类基因组里有多少个编码基因？"]:
        items.append({"q": q, "gold": None, "answerable": False, "term": None,
                      "freq": 0, "chunk_source": None, "chunk_heading": None})

    (WORK / "evalset40.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    n_a = sum(1 for x in items if x["answerable"])
    print(f"写出 evalset40.json · 可答 {n_a}（聚合 {agg}）· 不可答 {len(items)-n_a}\n")
    print("题目样例（术语 / 频次 / 金标首句）：")
    for x in items[:8]:
        print(f"   [{x['freq']:2d}] {x['q']}")
        print(f"        {x['gold'][:76]}")


if __name__ == "__main__":
    main()
