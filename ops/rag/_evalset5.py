"""RAG 评测集 v5：只出**可检索的实体型问题**（当前在用的就是这一版）。

为什么前四版都不行
------------------
v1 章节标题 → 金标是目录行
v2 `X是Y` 不过滤 → 「它保证的」
v3 加虚词黑名单 → 「也就」「如果」
v4 加词性过滤 → 抽到了「原因」「前提」「结果」「三者」这类**泛词**，
   检索系统无从下手（"什么是原因"在 4.5 万个块里没有明确候选），
   recall@2 = 5.9% 反映的是题目不可检索，不是检索器差。

这一版：**术语必须有区分度**
----------------------------
① 术语含 ≥2 个 ASCII 字母（L1/CNOT/BPE/Redis 这类专名），或
② 中文术语 4 字以上且在整个语料里出现 **2–30 次**（太常见=泛词，太少见=孤例）
③ 题干 `什么是X？` / `X 的作用是什么？`
④ 金标仍是原文整句，可回溯
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import defaultdict

WORK = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\rag\_data")
BAD_HEAD = re.compile(r"目录|前言|序言|索引|参考文献|附录|致谢|封面|版权|译者|习题")
BAD_TERM = re.compile(r"[的了吗呢是那它为所而且但若是把被和与或你我们]")
DEF = re.compile(
    r"^(?:所谓)?([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9\-_（）()·/ .]{1,17}?)"
    r"(?:是指|是一种|是|指|即|称为|定义为|的作用是|用来|用于)(.{12,140})")


def distinctive(term: str, freq: int) -> bool:
    if term in ("这个", "那个", "一种", "什么"):
        return False
    if BAD_TERM.search(term):
        return False
    asc = sum(1 for ch in term if ch.isascii() and ch.isalpha())
    cn = sum(1 for ch in term if "\u4e00" <= ch <= "\u9fff")
    if asc >= 2:                      #: 专名/缩写
        return True
    return cn >= 4 and 2 <= freq <= 30   #: 中文术语，既不是泛词也不是孤例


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
            if not (18 <= len(s) <= 150):
                continue
            m = DEF.match(s)
            if not m:
                continue
            term = m.group(1).strip(" .·")
            freq[term] += 1
            cand.append({"term": term, "gold": s + "。", "heading": c["heading"],
                         "source": c["source"]})
            break

    real = [x for x in cand if distinctive(x["term"], freq[x["term"]])]
    print(f"定义句 {len(cand)} · 可检索术语 {len(real)} "
          f"（{len({x['term'] for x in real})} 个不同术语）")

    seen, items = set(), []
    for x in sorted(real, key=lambda y: freq[y["term"]]):
        if x["term"].lower() in seen:
            continue
        seen.add(x["term"].lower())
        items.append({"q": f"什么是{x['term']}？", "gold": x["gold"], "answerable": True,
                      "term": x["term"], "freq": freq[x["term"]],
                      "chunk_source": x["source"], "chunk_heading": x["heading"]})
        if len(items) >= 30:
            break

    for q in ["2026 年诺贝尔物理学奖授予了谁？", "北京地铁 19 号线一共有多少座车站？",
              "《山海经》里记载了多少座山？", "国际空间站当前在轨的宇航员有几位？",
              "比亚迪 2025 年第三季度的营收是多少？", "《永乐大典》现存多少册？",
              "土星环的厚度大约是多少公里？", "中国人民银行 2026 年 10 月的 LPR 是多少？",
              "利物浦足球俱乐部上一场主场比赛的比分是多少？", "人类基因组里有多少个编码基因？"]:
        items.append({"q": q, "gold": None, "answerable": False, "term": None, "freq": 0,
                      "chunk_source": None, "chunk_heading": None})

    (WORK / "evalset40.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    n_a = len(items) - 10
    print(f"写出 evalset40.json · 可答 {n_a} · 不可答 10\n")
    for x in items[:12]:
        g = (x["gold"] or "（不可答）")[:70]
        print(f"   [{x['freq']:2d}] {x['q']}")
        print(f"        {g}")


if __name__ == "__main__":
    main()
