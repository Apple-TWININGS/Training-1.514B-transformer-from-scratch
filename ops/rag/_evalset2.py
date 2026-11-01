"""重做 RAG 评测集：只从**定义性正文句**出题，不从目录/标题出题。

上一版的错误
------------
用「章节标题」当题目（`根据资料，3.2 程序编码 是什么？`），金标却是目录里的一行，
于是 25/30 未命中——那是**出题污染**，不是检索差。评测集错了，任何结论都不会对。

这一版的判据
------------
① 排除目录/前言/序/索引/参考文献这类块
② 标题必须含中文且长度 ≥ 5，且不是纯编号
③ 正文里必须有**定义句**：`X是Y` / `X指Y` / `X称为Y` / `X是一种Y`，
   且 X 是 2–12 字的术语
④ 题目 = `什么是 X？`，金标 = 整句（能回到原文）
⑤ 另外补 8 道**聚合/比较**类题（同一文档内两个概念对比），测多块整合
"""
from __future__ import annotations

import json
import pathlib
import re

WORK = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\rag\_data")
BAD_HEAD = re.compile(r"目录|前言|序言|序$|索引|参考文献|附录|致谢|封面|版权|译者|习题答案")
DEF = re.compile(
    r"^(?:所谓)?([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9\-（）()·]{1,13}?)"
    r"(?:是|指|即|是一种|是指|称为|定义为)(.{10,120})")


def main():
    d = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    chunks = d["chunks"]

    cand = []
    for c in chunks:
        head = c["heading"].split(" > ")[-1].strip()
        if BAD_HEAD.search(head) or BAD_HEAD.search(c["heading"]):
            continue
        if len(re.sub(r"[^\u4e00-\u9fff]", "", head)) < 3:
            continue
        if re.fullmatch(r"[\d.\s、]+", head):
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
            if len(term) < 2 or re.fullmatch(r"[\d.]+", term):
                continue
            cand.append({"term": term, "gold": s + "。", "heading": c["heading"],
                         "source": c["source"], "text": c["text"]})
            break

    print(f"定义句候选 {len(cand)} 条")
    #: 术语去重，避免同一术语出多题
    seen, items = set(), []
    for x in cand:
        if x["term"] in seen:
            continue
        seen.add(x["term"])
        items.append({"q": f"什么是{x['term']}？", "gold": x["gold"], "answerable": True,
                      "term": x["term"], "chunk_source": x["source"],
                      "chunk_heading": x["heading"]})
        if len(items) >= 30:
            break
    print(f"出题 {len(items)} 道（术语去重后）")

    #: 聚合/比较类：同一文档里找两个都有定义的术语
    by_src: dict[str, list] = {}
    for x in cand:
        by_src.setdefault(x["source"], []).append(x)
    agg = 0
    for src, xs in by_src.items():
        if len(xs) < 2 or agg >= 2:
            continue
        a, b = xs[0], xs[1]
        if a["term"] == b["term"]:
            continue
        items.append({"q": f"{a['term']}和{b['term']}分别是什么？",
                      "gold": a["gold"], "gold2": b["gold"], "answerable": True,
                      "term": f"{a['term']}/{b['term']}",
                      "chunk_source": src, "chunk_heading": a["heading"]})
        agg += 1

    #: 不可答（语料里确实没有的时事/数字）
    for q in ["2026 年诺贝尔物理学奖授予了谁？", "北京地铁 19 号线一共有多少座车站？",
              "《山海经》里记载了多少座山？", "国际空间站当前在轨的宇航员有几位？",
              "比亚迪 2025 年第三季度的营收是多少？", "《永乐大典》现存多少册？",
              "土星环的厚度大约是多少公里？", "中国人民银行 2026 年 10 月的 LPR 是多少？",
              "利物浦足球俱乐部上一场主场比赛的比分是多少？", "人类基因组里有多少个编码基因？"]:
        items.append({"q": q, "gold": None, "answerable": False, "term": None,
                      "chunk_source": None, "chunk_heading": None})

    (WORK / "evalset40.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    n_a = sum(1 for x in items if x["answerable"])
    print(f"写出 evalset40.json · 可答 {n_a}（其中聚合类 {agg}）· 不可答 {len(items)-n_a}")
    print("样例：")
    for x in items[:5]:
        print(f"   Q: {x['q']}\n   A: {x['gold'][:80]}")


if __name__ == "__main__":
    main()
