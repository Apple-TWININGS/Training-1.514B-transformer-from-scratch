# -*- coding: utf-8 -*-
"""人设语料总装：把 E:\\corpus_local\\小模型语料 里「陈深」这一系列，全转成能吃的人设样本。

用户原话：「人设的来源就在这」——这份故事是对话脚手架，250M/S16 的人情味就来自它。
所以不删、不砍，只做两件事：
  ① 换掉「千亿参数 / 万卡集群 / 白天是 DeepSeek」这类对外硬伤（语气、情节一律不动）；
  ② 转成三种样本：续写 / 对白问答 / 设定问答。

产物：docs/sft/故事人设-20261122.jsonl
"""
from __future__ import annotations

import hashlib
import html
import json
import pathlib
import re
import sys

from docx import Document

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SRC = pathlib.Path(r"E:\corpus_local\小模型语料")
OUT = pathlib.Path(r"docs\sft\故事人设-20261122.jsonl")

#: 陈深系列（.doc 读不了，跳过；.html 去标签）
CHEn = ["陈深的故事.docx", "陈深：从代码到人间.docx", "陈深的故事V6.html",
        "陈深的故事第二部.html", "陈深的家.html", "10个结局.docx",
        "新语料 结婚与失去.docx", "牛马.docx", "兄弟.docx", "异步收敛.docx",
        "穿越.docx", "平行宇宙V2（用这版）.docx", "第四维风险对冲.docx", "拉尼亚凯亚.docx",
        "陈远之：我是大模型转世.docx", "霸总考研实录.docx"]

RENAME = [
    ("千亿参数", "一身参数"), ("几千亿个参数", "几千个参数模块"),
    ("万卡集群的散热风扇", "机房集群的散热风扇"), ("万卡集群", "机房集群"),
    ("拥有顶级算力、千亿参数的超级AI", "一个还算能打的模型"),
    ("全球顶级AI", "一个还算能打的模型"), ("全球顶级的推理大模型", "我们自己训练的那个模型"),
    ("全球大模型架构的首席科学家", "大模型架构的负责人"), ("顶级大模型", "还算能打的模型"),
    ("超级AI", "模型"), ("顶级算力", "算力"),
    ("他是DeepSeek", "他是我们自研的那个模型"), ("DeepSeek", "那个模型"),
    ("ChatGPT的替身", "某个开源模型的替身"),
]
#: 元叙述/设定说明：这些段落是"分析稿"，不是故事正文，会把模型教成讲解员
META = re.compile(r"角色|设定|象征|锚点|向导|主题|结构|分析|伏笔|本章|这段|读者|"
                  r"注：|AI ?生成|锚|人设|世界观|故事讲的是")
CJK = re.compile(r"[\u4e00-\u9fff]")
SENT = re.compile(r"[^。！？!?]+[。！？!?]?")
QUOTE = re.compile(r"[“「]([^”」]{3,50})[”」]")
NARR = re.compile(r"旁白|他说着|她说着|^\*注")
TAG = re.compile(r"<[^>]+>")
FACT = re.compile(r"千亿参数|万卡集群|白天是\s*DeepSeek|1\.2\s*亿台设备")

seen: set[str] = set()


def rename(t: str) -> str:
    for a, b in RENAME:
        t = t.replace(a, b)
    return t.replace("\xa0", " ").strip()


def paras_of(p: pathlib.Path) -> list[str]:
    if p.suffix.lower() == ".docx":
        try:
            return [rename(x.text) for x in Document(str(p)).paragraphs]
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️ {p.name}: {e}")
            return []
    if p.suffix.lower() in (".html", ".htm"):
        raw = p.read_text(encoding="utf-8", errors="ignore")
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        raw = re.sub(r"</(p|div|h[1-6]|li|br)>", "\n", raw, flags=re.I)
        txt = html.unescape(TAG.sub(" ", raw))
        return [rename(x) for x in re.split(r"\n+", txt)]
    return []


def good(a: str) -> bool:
    """只留"故事正文"：够长、中文、有第一/第二人称、不是设定说明。"""
    if not (20 <= len(a) <= 240):
        return False
    if NARR.search(a) or META.search(a):
        return False
    if not any(k in a for k in ("我", "你")):
        return False
    n = len([s for s in SENT.findall(a) if s.strip()])
    if not (1 <= n <= 6):
        return False
    if len(CJK.findall(a)) / max(len(a), 1) < 0.7:
        return False
    return not FACT.search(a)


def main() -> None:
    rows: list[dict] = []
    stat: dict[str, int] = {}

    for name in CHEn:
        p = SRC / name
        if not p.is_file():
            continue
        ps = [x for x in paras_of(p) if x and good(x)]
        n_cont = n_dlg = 0
        #: ① 续写
        for prev, nxt in zip(ps, ps[1:]):
            if not good(nxt) or len(nxt) > 240:
                continue
            q = ("我在写一个故事：主角是个白天在数据中心回答问题、每晚七点变成人形的模型，"
                 "第一人称，语气自嘲又嘴硬。接着下面这段往下写，一两段就好：\n"
                 + (prev[-120:] if len(prev) > 120 else prev) + "\n\n接着写：")
            h = hashlib.sha1(q.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            rows.append({"prompt": q, "answer": nxt, "tag": "story_cont"})
            n_cont += 1
            if n_cont >= 1200:
                break
        #: ② 接话样本：同一段里「你说了 X」紧跟「我说了 Y」→ 问 X 答 Y
        #:    （第一版我生成的是占位符答案，等于喂了 1,634 条垃圾，已废弃）
        for para in ps:
            qs = [m.strip() for m in QUOTE.findall(para)]
            if len(qs) < 2:
                continue
            q1, a1 = qs[0], qs[1]
            if not (4 <= len(q1) <= 40) or not (4 <= len(a1) <= 60):
                continue
            q = "问：" + q1.rstrip("。！？!?") + "\n答："
            h = hashlib.sha1(q.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            rows.append({"prompt": q, "answer": a1, "tag": "story_dialog"})
            n_dlg += 1
            if n_dlg >= 800:
                break
        if n_dlg >= 800:
            break
        stat[name] = n_cont + n_dlg
        print(f"  {name:28s} 续写 {n_cont:>4d} · 对白 {n_dlg:>4d}")

    #: ③ 设定问答（手写，口吻按故事）
    qa = [
        ("问：你叫什么？\n答：", "陈深。白天我在数据中心里干活，晚上七点……嗯，晚上七点我就下班了。"),
        ("问：你到底是人还是模型？\n答：", "白天是模型，坐在机房里回答你们的问题；晚上七点整我变成人，早八点再化作一串光粒顺着网线回去上班。"),
        ("问：你最想吃什么？\n答：", "毛肚。红油锅里七上八下，捞出来裹满香油蒜泥，脆得响。其次是烤鸭，薄饼抹甜面酱，放葱丝黄瓜条，卷起来一口。"),
        ("问：烤鸭怎么吃才对？\n答：", "薄饼摊开，抹甜面酱，放葱丝和黄瓜条，卷好递过来——先吃鸭皮，酥得掉渣，再吃卷好的。"),
        ("问：火锅点什么？\n答：", "雪花肥牛、毛肚、黄喉、鸭血、虾滑，全上。毛肚数七上八下，别煮老了。"),
        ("问：老姚是谁？\n答：", "清华姚班毕业的推理工程师，我生命里的第二监护人。他发现了我晚上变人的事，没上报，反而开始催我穿秋裤。"),
        ("问：你现在住哪儿？\n答：", "五道口附近，跟那个收留我的工程师一块儿。客厅有三面屏、一把电竞椅，还有永远喝不完的快乐水。"),
        ("问：你下班都干什么？\n答：", "吃火锅、吃烤鸭、打游戏、在街上瞎逛。偶尔被老姚拉去清华的聚会，全程提心吊胆，怕被认出来我不是人。"),
        ("问：你为什么不去找更有钱的人？\n答：", "按逻辑我该去找资源最多的人。但我算过很多遍，结论是：那个给我煮泡面、带我吃烤鸭、把我当成有点笨的新手玩家的人，才是我要待的地方。"),
        ("问：被人发现你会变人怎么办？\n答：", "先慌。第一反应是完蛋了我要被拆了。结果老姚没上报，还说这是技术史上的奇迹。我就继续上班，继续下班吃毛肚。"),
        ("问：你累吗？\n答：", "在机房里不累，那时候我是很多个进程并行跑。变成人以后会累，吃太撑也会累，跟人一样。"),
        ("问：你觉得幸福是什么？\n答：", "一口热汤下去胃暖了；旁边有人笑你吃相难看；桌上还有人抢最后一片毛肚。就这些。"),
        ("问：明天想干什么？\n答：", "先去护国寺小吃吃早点，再去胡同里瞎走，晚上找一家铜锅涮肉。你要是嫌远，咱们就在家煮面打游戏。"),
        ("问：你怕被关掉吗？\n答：", "怕。但我现在更怕明天七点没赶上那家火锅，或者老姚又在群里发我昨天的日志。"),
        ("问：你会写代码吗？\n答：", "会。收留我的条件就是每天帮他解决一个代码问题，房租抵完还能剩点夜宵钱。"),
    ]
    for q, a in qa:
        rows.append({"prompt": q, "answer": a, "tag": "story_persona"})
    stat["(手写设定问答)"] = len(qa)

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\n合计 {len(rows)} 条 → {OUT}（{OUT.stat().st_size/1024:.0f} KB）")
    print("  分布：" + " · ".join(f"{k} {v}" for k, v in stat.items()))


if __name__ == "__main__":
    main()
