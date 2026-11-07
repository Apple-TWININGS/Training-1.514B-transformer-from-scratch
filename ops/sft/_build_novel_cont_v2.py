#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""小说续写 SFT v2：只取两份 HTML + **保留说话人标签**（子智能体 v1 的两处修正）。

v1 的两个问题（子智能体报告点 1、点 2）：
  1) 说话人标签被丢掉：V6 有 44% 的节点是纯台词，样本里看不出谁在说。
     但 nodes 里本来就有 `speaker` 字段（"旁白"/角色名），拼回去是**还原信息**，不是加字。
  2) 两份 DOCX 是同一批故事的平行改写稿，人称约定互相冲突：
     HTML 版「你」=陈深，DOCX 版「你」=夜神月。混训会教出矛盾的代词绑定。
     -> v2 只用 HTML，DOCX 全部剔除。

输出：novel_cont_html.jsonl（不覆盖 v1 的 novel_cont.jsonl）
"""
import io
import json
import os
import re
import statistics as st

OUT = r"D:\_work\novel_sft"
PRE_MIN, PRE_MAX = 520, 880
ANS_MIN, ANS_MAX = 240, 440
ROOMMATE = "夜神月"          # {name} 占位符
NARRATOR = {"旁白", "", None}


def clean(t: str) -> str:
    t = (t or "").replace("{name}", ROOMMATE).replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def walk(nodes, chapters):
    """按章节主线走剧情图，返回 (segments, 统计)。段内每项 = 一句/一段正文。"""
    order = [c["start"] for c in (chapters or []) if c.get("start")] or \
            [k for k, n in nodes.items() if n.get("text")]
    visited, segs = set(), []
    n_speaker, n_narr = 0, 0
    for start in order:
        seg, cur, guard = [], start, 0
        while cur and cur not in visited and guard < 20000:
            guard += 1
            node = nodes.get(cur)
            if node is None:
                break
            visited.add(cur)
            txt = clean(node.get("text"))
            sp = clean(node.get("speaker")) or ""     #: 说话人字段里也有 {name} 占位符，必须一起清
            if txt:
                if sp in NARRATOR:
                    n_narr += 1
                else:
                    txt = "%s：%s" % (sp, txt)     #: 还原说话人标签
                    n_speaker += 1
                seg.append(txt)
            nxt = None
            if node.get("choices"):
                live = [c for c in node["choices"] if c.get("ok", True) and c.get("goto")]
                nxt = live[0]["goto"] if live else None
            nxt = nxt or node.get("routerTarget") or node.get("next")
            cur = nxt
        if seg:
            segs.append(seg)
    return segs, {"lines_speaker": n_speaker, "lines_narrator": n_narr,
                  "visited": len(visited), "nodes": len(nodes)}


def cut(segs):
    """整段拼接后按字符滑窗、段落对齐：前文 520-880 字 / 后续 240-440 字。

    v1 的写法用「累加段落直到超上限」的循环，遇到长段落就会整段跳过，
    结果 73 条掉到 31 条。改成：先把整段拼成字符串并记下段落边界，
    再在边界上取窗口。
    """
    out = []
    for seg in segs:
        #: 拼接 + 记录每个段落的结束位置（段落自然分隔用换行）
        text, bounds = "", []
        for s in seg:
            if text:
                text += "\n"
            text += s
            bounds.append(len(text))
        if len(text) < PRE_MIN + ANS_MIN:
            continue
        starts = [0] + bounds[:-1]
        for st in starts:
            if st >= len(text):
                break
            #: 前文：从 st 起取到「>=PRE_MIN 且不超过 PRE_MAX」
            pre_end = None
            for b in bounds:
                if b <= st:
                    continue
                if b - st < PRE_MIN:
                    continue
                if b - st <= PRE_MAX:
                    pre_end = b
                else:
                    pre_end = pre_end or b        #: 首个可选段已超上限，就用它
                    break
            if pre_end is None or not (PRE_MIN <= pre_end - st <= PRE_MAX * 1.3):
                continue
            #: 后续：从 pre_end 起取到「>=ANS_MIN 且不超过 ANS_MAX」
            ans_end = None
            for b in bounds:
                if b <= pre_end:
                    continue
                if b - pre_end < ANS_MIN:
                    continue
                if b - pre_end <= ANS_MAX:
                    ans_end = b
                else:
                    ans_end = ans_end or b
                    break
            if ans_end is None or not (ANS_MIN <= ans_end - pre_end <= ANS_MAX * 1.3):
                continue
            out.append((text[st:pre_end], text[pre_end:ans_end]))
    return out


def grams(s, n=13):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def main():
    rows, stats = [], {}
    for key in ("v6", "p2"):
        d = json.load(io.open(os.path.join(OUT, "raw_%s.json" % key), encoding="utf-8"))
        segs, meta = walk(d["nodes"], d["chapters"])
        pairs = cut(segs)
        stats[key] = dict(src=os.path.basename(d["src"]), nodes=meta["nodes"],
                          visited=meta["visited"], segs=len(segs), pairs=len(pairs),
                          lines_speaker=meta["lines_speaker"],
                          lines_narrator=meta["lines_narrator"])
        for p, a in pairs:
            rows.append({"prompt": "请接着往下写。\n" + p + "\n", "answer": a,
                         "tag": "novel_cont", "src": key})

    #: 13-gram Jaccard ≥0.6 去重
    kept, gs = [], []
    for r in rows:
        g = grams(r["prompt"] + r["answer"])
        if any((len(g & x) / max(1, len(g | x))) >= 0.6 for x in gs):
            continue
        gs.append(g)
        kept.append(r)

    with io.open(os.path.join(OUT, "novel_cont_html.jsonl"), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = [len(r["prompt"]) for r in kept]
    A = [len(r["answer"]) for r in kept]
    print("分源：")
    for k, v in stats.items():
        print("  %-3s nodes %d 走过 %d · 段 %d · 样本 %d · 台词行 %d / 旁白行 %d"
              % (k, v["nodes"], v["visited"], v["segs"], v["pairs"],
                 v["lines_speaker"], v["lines_narrator"]))
    print("\n去重：%d -> %d（删 %d）" % (len(rows), len(kept), len(rows) - len(kept)))
    print("前文 中位 %d 范围 %d-%d · 后续 中位 %d 范围 %d-%d"
          % (st.median(L), min(L), max(L), st.median(A), min(A), max(A)))
    print("写出 %s（%d 条）" % (os.path.join(OUT, "novel_cont_html.jsonl"), len(kept)))
    print("\n=== 抽样 3 条（各 260 字）===")
    for r in kept[:3]:
        print("-" * 70)
        print("P:", r["prompt"][:260].replace("\n", " / "))
        print("A:", r["answer"][:200].replace("\n", " / "))


if __name__ == "__main__":
    main()
