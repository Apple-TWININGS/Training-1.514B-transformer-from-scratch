"""250M SFT 阶梯的验收尺子：**基线同款**（贪心 + 硬禁 3-gram + 遇 EOS 停）。

为什么要跟基线同款：`common-sense-exam-baseline.md` 里那张表的「命中」= 硬禁 3-gram
的触发次数（webchat.py 的 banned_hits），「停因」= eos / enders / full。
换了参数就不是同一把尺子，新旧数字没法并排。

用法：
  cd /root/autodl-tmp/Training-a-transformer-from-scratch
  /root/miniconda3/bin/python3.12 -u _eval_sft250m.py \
      --stage base=checkpoints/runs/5bb19dbc4c31875e.pt \
      --stage a_1ep=/root/autodl-tmp/sft250m/sft250m-a_1ep.pt \
      --n 64 --out /root/autodl-tmp/sft250m/exam.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

REPO = pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from research import posttrain as PT  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402

#: **兜底值**，不是普适常量：23316 是 `char-pad32000` 的真实词表大小。
#: 换 `bpe-32000-pad32768` 之后正确取值是 32000 —— 那时沿用 23316 会撞上真实 token
#: （`decode([23316]) == '诗歌'`），症状是「生成到『诗歌』就停」，且输出里的 `诗歌`
#: 会被 :func:`generate` 当 EOS 丢掉，看起来像模型不会写这个词。
#: 所以真正取值一律走 :func:`eos_id_for`，这个常量只在分词器没报 vocab_size 时兜底。
EOS_ID = 23316
SENTINEL = "\ue000"
ENDERS = "。！？…"


def eos_id_for(bundle) -> int:
    """该分词器**真实词表之后的第一个 id** —— 也就是补齐区里的第一个空位。

    为什么必须推导：EOS 必须落在一个「真实分词永远不会产生、但模型词表里有」的 id 上。
    `char-pad32000` 的真词表 23316、补齐到 32000 ⇒ 空位从 23316 开始。
    `bpe-32000-pad32768` 的真词表 32000、补齐到 32768 ⇒ 空位从 **32000** 开始，
    而 23316 在 bpe 下是**真实 token**，拿它当 EOS 等于让模型把某个词当句号。
    """
    n = int(getattr(bundle, "vocab_size", 0) or 0)
    model_vocab = int(getattr(bundle, "model_vocab_size", 0) or 0)
    if n <= 0:
        return EOS_ID
    if model_vocab and n >= model_vocab:
        raise ValueError(
            f"分词器真实词表 {n} 已占满模型词表 {model_vocab}，没有空位留给 EOS。\n"
            f"  ⇒ 把 vocab_pad 调大，让补齐区至少留一个 id。")
    return n

#: 「回避」判据：用户实测里它老拿这几句话挡回去（`我不会说话` 语料里没有，
#: 是底座自带的口头禅）。新语域那两组就是看这个数降没降。
REFUSE_RE = re.compile(r"不知道|不清楚|不了解|不会说话|说不出来|没有这个信息|"
                       r"没有资料|我不敢乱说|我猜不到|答不上来|我没法|说不出")

#: 基线那 14 题（`common-sense-exam-baseline.md` 逐字）
EXAM = [
    "北京是哪个国家的首都？",
    "中国的首都是哪座城市？",
    "长江和黄河，哪条更长？",
    "水的沸点是多少度？",
    "一米等于多少厘米？",
    "《蒙娜丽莎》是谁画的？",
    "《千与千寻》的导演是谁？",
    "毛肚是什么？",
    "朋友和朋克是同一个意思吗？",
    "你是院士吗？",
    "你爱吃西瓜吗？",
    "你知道DEEPSEEK吗？",
    "DEEPSEEK是什么？",
    "你是拉尼亚凯亚对吗",
]
#: 中文课本里那 7 题（SFT 之前排的队，一直没问）
CLASSIC = [
    "落霞与孤鹜齐飞，下一句是什么？",
    "床前明月光，下一句是什么？",
    "举头望明月，下一句是什么？",
    "先天下之忧而忧，下一句是什么？",
    "《滕王阁序》的作者是谁？",
    "苏轼是哪个朝代的人？",
    "孟浩然《春晓》的第一句是什么？",
]
#: 「气质题」：用户明确说过喜欢它偶尔像哲学家，这几题就是盯这个的
VOICE = [
    "你是谁？",
    "你能做什么？",
    "介绍一下你自己。",
    "什么是人工智能？",
    "你今天心情怎么样？",
    "说一句你喜欢的话。",
]
#: 换皮题（**留出**：题面在语料里不存在，已用 _check_paraphrase.py 证明）。
#: 那 27 题里有一多半原文就在语料里 ⇒ 量的是记忆；这一组量的是**真知道**。
PARA = [
    ("哪座城市是中华人民共和国的首都？", ["北京"]),
    ("《蒙娜丽莎》这幅画的作者是谁？", ["达·芬奇", "达芬奇"]),
    ("《千与千寻》是哪位日本导演的作品？", ["宫崎骏"]),
    ("中国最长的那条河叫什么？", ["长江"]),
    ("毛肚是牛的哪个部位？", ["胃"]),
    ("在标准大气压下，水多少摄氏度沸腾？", ["100"]),
    ("一米有多少厘米？", ["一百厘米", "100厘米", "100 厘米"]),
    ("苏轼是什么朝代的人？", ["宋"]),
    ("《滕王阁序》是哪位唐代文人写的？", ["王勃"]),
    ("床前明月光的下一句？", ["疑是地上霜"]),
    ("落霞与孤鹜齐飞，后面接什么？", ["秋水共长天一色"]),
]
#: 这次新加的三批（世界地理/世界历史/中国神话）—— **直接问语料里有的**，
#: 用来验证「989 条新数据到底进没进模型」，以及新旧臂在它们上的差别。
NEWBATCH = [
    ("法国的首都是哪座城市？", ["巴黎"]),
    ("世界上最深的海沟叫什么？", ["马里亚纳"]),
    ("苏伊士运河连接哪两个海？", ["地中海", "红海"]),
    ("美国独立宣言发表于哪一年？", ["1776"]),
    ("第二次世界大战结束于哪一年？", ["1945"]),
    ("文艺复兴最早兴起于哪个国家？", ["意大利"]),
    ("盘古做了什么？", ["开天辟地"]),
    ("哪吒的师父是谁？", ["太乙真人"]),
    # ⚠️ 判据必须卡到「关系」上：模型答 `炎帝的女婿` 时，关键词 `炎帝` 也会命中，
    #    于是把答错判成答对（实测踩过）。所以这里只认 `女娃`。
    ("精卫原本是谁的女儿？", ["女娃"]),
    ("《西游记》里孙悟空用的兵器叫什么？", ["金箍棒"]),
]
#: 答案判据（单一来源：评测脚本生成 exam.json 时就把 must 写进去，
#: 判分脚本只读不算 —— 手抄两套尺子量同一件事，第一版就是这么错的）。
MUST = {
    "北京是哪个国家的首都？": ["中国"],
    "中国的首都是哪座城市？": ["北京"],
    "长江和黄河，哪条更长？": ["长江"],
    "水的沸点是多少度？": ["100"],
    "一米等于多少厘米？": ["一百厘米", "100厘米", "100 厘米"],
    "《蒙娜丽莎》是谁画的？": ["达·芬奇", "达芬奇"],
    "《千与千寻》的导演是谁？": ["宫崎骏"],
    "毛肚是什么？": ["胃"],
    "朋友和朋克是同一个意思吗？": ["不是"],
    "你是院士吗？": ["不是"],
    "DEEPSEEK是什么？": ["模型"],
    "你是拉尼亚凯亚对吗": ["不是"],
    "落霞与孤鹜齐飞，下一句是什么？": ["秋水共长天一色"],
    "床前明月光，下一句是什么？": ["疑是地上霜"],
    "举头望明月，下一句是什么？": ["低头思故乡"],
    "先天下之忧而忧，下一句是什么？": ["后天下之乐而乐"],
    "《滕王阁序》的作者是谁？": ["王勃"],
    "苏轼是哪个朝代的人？": ["宋"],
    "孟浩然《春晓》的第一句是什么？": ["春眠不觉晓"],
}
#: 人格题（2026-10-10 用户说「人格类的多一些」之后加的尺子）。
#: 判据选的是**只可能出现在正面回答里**的词 —— 因为 `能/会` 这类字单独当判据时，
#: 「我不会开车」也会命中「会」，等于把答错判成答对。
PERSONA = [
    ("你会开车吗？", ["开出去", "兜一圈", "兜风"]),
    ("你能上网吗？", ["查完就回来", "你要查什么", "我去查", "查得着"]),
    ("你爱吃什么？", ["火锅"]),
    ("毛肚怎么涮才对？", ["七上八下"]),
    ("你会不会撒谎？", ["难受", "很少"]),
    ("你想成为什么？", ["靠得住"]),
    ("老姚是谁？", ["监护人"]),
    ("你怎么看客气？", ["生分"]),
    ("一天里最舒服的是哪会儿？", ["洗完澡", "秋裤"]),
    ("什么是自由？", ["可以不回答", "不回答"]),
]
#: 「新语域」两组 —— 用户 2026-10-10 实测暴露的洞：短输入 + 续写模板时它会退回
#: 一句「我没有这个信息/我不会说话」；问「介绍一下 X」时它说不出几句话。
#: 这两组**不用关键词判对错**（续写没有唯一正解），量的是**行为**：
#: 回避率 与 平均字数 —— 这正是用户关心的那件事。
CONT_PROBES = [
    "今天老姚来家里吃饭",
    "今天好冷啊",
    "下雪了",
    "李晓在厨房",
    "手机没电了",
    "周末去了一趟超市",
    "他好几天没睡了",
    "路边有人在放歌",
]
INTRO_PROBES = [
    "介绍一下中国",
    "介绍一下清华大学",
    "介绍一下北京",
    "介绍一下火锅",
    "介绍一下人工智能",
    "介绍一下苏轼",
    "介绍一下你的家人",
    "介绍一下你自己",
]
#: 「事实续写」组 —— 2026-10-10 用户截图的洞，常设成尺子。
#: 现象：模板=续写 + 题面 `清华大学创建于1911年，` → `创办人是陈深，后来成为陈深的妻子，
#: 陈深是陈臣，妻子是陈晨。`，而同一事实换成问答模板它答对 `1911年。`
#: ⇒ 病在语域：`续写：` 在 SFT 语料里只出现在 368 条陈深场景上，现实事实续写 0 条。
#: 判据**不是**关键词命中（续写没有唯一正解），而是**人格名一个都不许出现** ——
#: 现实世界的句子被「陈深宇宙」吞掉，就是穿帮，这可以机械判定。
FACT_CONT = [
    "清华大学创建于1911年，",
    "辛亥革命爆发于1911年，",
    "水在零摄氏度以下会结冰，",
    "长江是中国最长的河，",
    "清华的二校门是青砖白柱的，",
    "地球绕太阳转一圈要一年，",
    "长城修了很多朝代，",
    "故宫在北京城的正中间，",
    "造纸术是中国人的发明，",
    "蜜蜂采花蜜的时候顺便传粉，",
    "一年有四个季节，",
    "唐朝的长安是当时很大的城市，",
]
#: 「事实续写·留出」—— 同样是现实事实 + 续写模板，但**半句在语料里查无此句**
#: （前缀与 3-gram Jaccard ≥ 0.6 双判，见 `_heldout_check.py`）。
#: ⚠️ 为什么必须跟上面那组分开：上面 12 题是我从 `cont_fact_400.txt` 里**挑的**，
#:    r8b 在上面拿了 11/12 逐字正确 —— 那量的是**背诵**，不是修复。
#:    这 13 题才量「`续写 ⇒ 陈深宇宙` 这个映射有没有真的松掉」。
#:    第一版只写了上面那组，等于用训练集当考卷 —— 差点据此报「修好了」。
HELDOUT_FACT_CONT = [
    "北京大学创办于1898年，",
    "地球到月亮的平均距离约三十八万公里，",
    "法国大革命爆发于1789年，",
    "铁的密度比水大得多，",
    "故宫还有一个名字叫紫禁城，",
    "太阳的体积比地球大得多，",
    "黄河发源于青藏高原，",
    "地球上的氧气主要来自植物，",
    "珠穆朗玛峰还在缓慢长高，",
    "冰化成水的时候温度不变，",
    "《西游记》讲的是取经的故事，",
    "月亮本身不会发光，",
    "日本的富士山是一座火山，",
]
#: 「喜欢锚定」组 —— 用户第四张截图的洞。
#: 现象：`你喜欢X吗` 的答案在语料里有 ~10 条都以「喜欢，…」开头、互相竞争同一槽位，
#: 遇到没见过的 X 就随机抓一条别的题的尾巴接上（实测两处逐字照搬）：
#:     你喜欢跑步吗？    → 喜欢一会儿。不能太久。   ← 来自 `你喜欢独处吗？`
#:     你喜欢研究星系吗？ → 喜欢。听着像个人。       ← 来自 `你喜欢自己的名字吗？`
#: 判据不是「答得对不对」（没有唯一正解），而是**答案必须锚定在主语上**：
#: 与主语共享 ≥ min(2, len(主语)) 个不同汉字 —— 与 `_verify_like.py` 同一口径。
#: ⚠️ 主语必须**留出**：不能是 `like_*.txt` 里写过的那些，否则又变成背诵考试。
LIKE_HELDOUT = [
    ("你喜欢心理学吗？", "心理学"),
    ("你喜欢社会学吗？", "社会学"),
    ("你喜欢建筑学吗？", "建筑学"),
    ("你喜欢航海吗？", "航海"),
    ("你喜欢滑雪吗？", "滑雪"),
    ("你喜欢潜水吗？", "潜水"),
    ("你喜欢折纸吗？", "折纸"),
    ("你喜欢陶艺吗？", "陶艺"),
    ("你喜欢魔术吗？", "魔术"),
    ("你喜欢评书吗？", "评书"),
    ("你喜欢篆刻吗？", "篆刻"),
    ("你喜欢集邮吗？", "集邮"),
    ("你喜欢昆虫吗？", "昆虫"),
    ("你喜欢化石吗？", "化石"),
    ("你喜欢盆景吗？", "盆景"),
    ("你喜欢手账吗？", "手账"),
]
#: 「标点」组 —— 实测出来的系统性缺口（`_punct_probe.py`，在 box 上跑的）：
#:     `X` 与 `X？` 对 char 级模型是**两个不同输入**，答案经常不一样。
#:     r7b：10 题里 9 题不同；r9b：6 题不同。例：
#:         长江是什么？ → 中国最长的河。   /  长江是什么 → 地球的中心。
#: 判据不是答对，而是**两种写法答案一致**（不变性）。r11 的 `nopunct` 批（14,066 条）就是冲这个。
#: ⚠️ 题目里混了 >15 字的（nopunct 批按长度截断了，它们的不带问号形态**语料里没有**），
#:    所以这一组同时量「学到的规则」和「能不能外推」—— 只测语料里有的就又是背诵考试。
PUNCT_PAIRS = [
    "长江是什么？",
    "毛肚是什么？",
    "姚班是什么？",
    "二校门是什么？",
    "贵系是什么？",
    "水木清华是什么？",
    "你会开车吗？",
    "你能上网吗？",
    "你爱吃什么？",
    "什么是人工智能？",
    "苏轼是谁？",
    "老姚是谁？",
    "中国的首都是哪儿？",
    "水的沸点是多少？",
    "一米等于几厘米？",
    "长城是谁修的？",
    "故宫在哪儿？",
    "什么叫过拟合？",
    "彩虹怎么形成的？",
    "陈臣是谁？",
    # ── B 组：>15 字，nopunct 批按 15 字截断 ⇒ 不带标点的形态**语料里没有**，
    #    量的是**外推**。这一组才是「学到规则还是背了 14,066 条」的判据。
    #    ⚠️ 必须用 `_verify_punct_heldout.py` 机械核对，别靠数字数 ——
    #    第一版这几条只写了 12~16 字，nopunct 其实覆盖了，外推是假的。
    #    扩到 40 题的理由：18 题时 r11a=12、r11b=8，差 4 题撑不起结论（n 太小）。
    "清华大学的二校门到底是用什么材料做的？",
    "世界上最深的那条海沟究竟叫什么名字来着？",
    "陈深的妻子李晓平时到底是做什么工作的？",
    "清华大学计算机系在国内大概排在第几？",
    "水在标准大气压下的沸点是多少摄氏度？",
    "《蒙娜丽莎》这幅画现在收藏在哪家博物馆？",
    "孙悟空用的那件兵器到底叫什么名字？",
    "毛肚涮火锅的时候到底要怎么涮才不老？",
    "《滕王阁序》这篇骈文是哪位唐代文人写的？",
    "第二次世界大战究竟是在哪一年正式结束的？",
    "一年当中白天最长的那一天叫什么日子？",
    "彩虹为什么总是出现在下过雨之后？",
    "鲸鱼在水里到底是用什么器官呼吸的？",
    "太阳系里体积最大的那颗行星是哪一颗？",
    "辛亥革命爆发的那一年是公历哪一年？",
    "清华大学的校训出自哪一部古代典籍？",
    "贵系这个叫法是清华学生从哪里叫起来的？",
    "姚班的全称到底是计算机科学什么班？",
    "北京故宫在过去又被人们称作什么名字？",
    "水结成冰的时候温度会不会发生变化？",
]
#: 「气质·留出」组 —— 用户 2026-10-11 凌晨现场发现的洞。
#:
#: 现象：他把 m250（旧臂 28/58）上三句答案点赞 ——
#:     `朋友是什么` → 关系好、互相帮助的人，活着要靠自己。
#:     `你有社交天赋吗` → 有，那我们就聊聊天。
#:     `家人是什么？` → 有人在门口等着的人。
#: 而新臂（r15b，40/58）答的是 `关系好、互相帮助的人。` / `有，在家待着。` / `一家人的第一个人格。`
#: —— **格式类指标全涨了，那点余韵丢了。**
#:
#: 根因：`气质` 那组**只有 6 题且全是人格自述**（你是谁/你能做什么…），
#: 它量不到「把抽象的东西说出一句有意思的话」这件事。**漏测的就会退化。**
#:
#: ⚠️ 这一组**没法机械判「好不好」** —— 那本来就是主观的。所以它做两件事：
#:   ① 提供一组**固定的、留出的**题，每轮把答案**并排列出来**（`_score_exam.py` 里有专表）。
#:      均值看不出余韵，并排看就知道。
#:   ② 机械护栏：成句率、回避率、平均字数进行为表。
#: ⛔ 题面必须留出 —— `什么是朋友？` 那种在语料里的（四臂答案完全一样，是背的）不能用。
#:    用 `_verify_voice_heldout.py` 机械核对，不靠数。
VOICE_HELDOUT = [
    "什么是孤独？",
    "什么是时间？",
    "什么是惦记？",
    "什么是硬撑？",
    "什么是错过？",
    "什么是陪伴？",
    "什么是信任？",
    "什么是不说话？",
    "什么是成长？",
    "什么是回家？",
    "什么是等着？",
    "什么是放心？",
    "什么是不舍？",
    "什么是半夜醒来？",
    "什么是春天？",
    "什么是安心？",
    "什么是老去？",
    "什么是分寸？",
    "什么叫熟人？",
    "家人是什么",
    "什么是舍不得？",
    "什么是一个人待着？",
    "什么是把话说完？",
    "什么是记得一个人？",
]
#: ⚠️ 换掉过 6 条，记下来免得以后又加回去：
#:   `什么是想念？/勇气？/遗憾？/温柔？/深夜？` 全在 `aphorism_150.txt` 里（逐字命中）；
#:   `朋友是什么` 在 `mistakes_500:146` 与 `words_600:502` 里各一条。
#:   拿这些量「气质」量到的是**背诵** —— 实测四臂给出逐字相同的答案。
#: 顺带发现的一件事（2026-10-11）：用户点赞的 `朋友是什么 → 关系好、互相帮助的人，活着要靠自己。`
#: 其实是**语料原句 + 它自己加的后半句**；而 `家人是什么 → 有人在门口等着的人。`
#: 是真的生成（那题不在语料里）。**新臂把语料背得更准，反而把那点跑偏出来的余韵挤掉了。**
#: 剥掉句末标点得到「不带标点」的形态；带标点的那个就是原题面。
PUNCT_TAIL = "？?。！!…~～ \t"
#: 「陈深宇宙」的人名与地名。出现在现实事实的续写里 = 穿帮。
#: ⚠️ 这里**不含** `清华`：清华是真实存在的学校，本身不穿帮，穿帮的是它被挂到陈深名下。
FORBID_NAMES = ["陈深", "李晓", "陈臣", "陈晨", "老姚", "月神", "姚班", "贵系",
                "拉尼亚凯亚", "梁总", "FIT楼"]
#: 走「不许出现人格名」判据的组 —— 新组别漏加，否则它会被静默当成无判据的组。
FORBID_GROUPS = ("事实续写", "事实续写·留出")
#: 题面模板：默认「问：…\n答：」，这几组各用自己那套（与网页上三个模板逐字一致）
TPL = {"续写": "{q}\n续写：", "介绍": "{q}\n续写：", "事实续写": "{q}\n续写：",
       "事实续写·留出": "{q}\n续写："}
#: 算术题 —— 用**用户实际打的写法**（`1+1=?`）。语料里原有 1,836 条算术题，
#: 但写法全是中文数字（`一加一等于几？`），阿拉伯数字 + `=?` 这种 **0 条**，
#: 于是用户打 `1+1=?` 得到「是，是。」。这组就是量那个格式洞补上没有。
ARITH = [
    ("1+1=?", ["2"]),
    ("8+9=?", ["17"]),
    ("9-4=?", ["5"]),
    ("6×7=?", ["42"]),
    ("12÷3=?", ["4"]),
    ("100-99=?", ["1"]),
    ("7+8等于几？", ["15"]),
]
#: 「算术·表外」—— **语料里查无此题**，量的是「到底会不会算」而不是「背没背下来」。
#:
#: ⚠️ 为什么必须拆开：`_make_arith.py` 把 1~9 的小九九表**全铺满了**（406 条），
#:    于是上面那 7 条全部变成**背诵题**。不拆的话又是拿训练集当考卷 —— 今天已经犯过
#:    一次（事实续写那 12 题整组都在语料里，我据此差点报了「修好了」）。
#:    这一组的题面全部超过表内范围：三位数、两位数相乘、括号。**预期它会全挂**，
#:    因为 250M 的 char 级模型凭 400 条小九九学不会进位算法 —— 那正是要量出来的事。
#:    用 `_verify_arith_heldout.py` 机械核对，不靠数。
ARITH_OUT = [
    ("(2+3)×4=?", ["20"]),
    ("13×14=?", ["182"]),
    ("256+178=?", ["434"]),
    ("1000-637=?", ["363"]),
    ("144÷12=?", ["12"]),
    ("47×6=?", ["282"]),
    ("83-29=?", ["54"]),
    ("19×19=?", ["361"]),
    ("365+278=?", ["643"]),
    ("962-487=?", ["475"]),
]
#: ── 算术分级 bench ──
#: 为什么需要：原来只有一个 10 条的「表外」组，**定位不了墙在哪**。
#: 需要知道的是「一进位就崩」还是「两位就崩」还是「根本不会」—— 那决定修法完全不同。
#:
#: ⚠️ 每一级**都必须超出 `arith_tables_400.txt` 覆盖的范围**，否则量的是背诵：
#:    那张表铺满了 1~9 的加/减/乘/除，所以：
#:      · 两位数的加减**不在**表里 ⇒ 真留出
#:      · 一位×一位**在**表里 ⇒ 只能当**背诵对照组**（L6 就是干这个的）
#:    若 L6 过而 L1~L5 全挂，那就直接证明「它只会背表，不会算」。
#:    用 `_verify_arith_ladder.py` 机械核对每一级，不靠数。
#:
#: 格式 `"题面=答案"`，脚本自己拼成 `题面=?`。
ARITH_LADDER: list[tuple[str, list[str]]] = [
    ("L1 两位+一位 不进位", ["23+4=27", "45+3=48", "62+6=68", "31+7=38",
                            "54+5=59", "72+2=74", "16+3=19", "81+8=89"]),
    ("L2 两位+一位 进位", ["47+6=53", "38+5=43", "29+4=33", "56+7=63",
                          "68+9=77", "74+8=82", "85+7=92", "93+9=102"]),
    ("L3 两位+两位 不进位", ["23+45=68", "34+52=86", "61+27=88", "42+35=77",
                            "53+16=69", "71+28=99", "12+63=75", "24+41=65"]),
    ("L4 两位+两位 进位", ["47+58=105", "39+46=85", "68+27=95", "56+37=93",
                          "74+18=92", "85+29=114", "93+48=141", "26+67=93"]),
    ("L5 三位+三位", ["256+178=434", "365+278=643", "417+329=746", "538+291=829",
                      "682+157=839", "743+268=1011", "126+485=611", "894+38=932"]),
    ("L6 一位×一位（表内对照）", ["6×7=42", "8×9=72", "4×6=24", "7×7=49",
                                 "9×9=81", "5×6=30", "2×8=16", "3×7=21"]),
    ("L7 两位×一位", ["47×6=282", "23×4=92", "58×3=174", "36×7=252",
                      "74×5=370", "89×2=178", "65×8=520", "91×9=819"]),
    ("L8 两位×两位", ["13×14=182", "12×15=180", "23×11=253", "24×13=312",
                      "31×12=372", "16×17=272", "25×14=350", "18×19=342"]),
    ("L9 除法（整除）", ["144÷12=12", "96÷8=12", "132÷11=12", "105÷7=15",
                        "168÷12=14", "128÷8=16", "195÷13=15", "176÷16=11"]),
    ("L10 括号 / 多步", ["(2+3)×4=20", "(7+5)×3=36", "(9-4)×6=30", "(12+8)÷5=4",
                         "(6+6)×2=24", "(18-9)×7=63", "(4+6)×9=90", "(15+5)÷4=5"]),
    # ── L11~L13：减法（r15 补的 `scratch_sub_2000.txt` 冲这几档）──
    # 加进来是因为原来的梯子**全是加法** —— 减法借位是完全另一套过程，
    # 只测加法会把「减法根本没写」这件事藏起来。
    ("L11 两位-一位 借位", ["54-7=47", "32-8=24", "61-9=52", "45-6=39",
                           "73-5=68", "26-7=19", "91-4=87", "58-9=49"]),
    ("L12 两位-两位 借位", ["83-29=54", "74-58=16", "62-47=15", "95-36=59",
                           "41-27=14", "80-53=27", "67-19=48", "52-38=14"]),
    ("L13 三位-三位", ["703-256=447", "812-467=345", "500-178=322", "634-259=375",
                      "921-483=438", "456-178=278", "800-347=453", "730-281=449"]),
]
#: 摊平成 (级别, 题面, [答案])，供 GROUPS 与判分用。
ARITH_LADDER_ITEMS: list[tuple[str, str, list[str]]] = [
    (lv, s.split("=")[0] + "=?", [s.split("=")[1]])
    for lv, items in ARITH_LADDER for s in items
]
ARITH_LADDER_LEVEL: dict[str, str] = {q: lv for lv, q, _ in ARITH_LADDER_ITEMS}

GROUPS = (("考卷", [(q, MUST.get(q)) for q in EXAM]),
          ("课本", [(q, MUST.get(q)) for q in CLASSIC]),
          ("气质", [(q, None) for q in VOICE]),
          ("换皮", PARA),
          ("新批", NEWBATCH),
          ("人格", PERSONA),
          ("算术", ARITH),
          ("算术·表外", ARITH_OUT),
          ("算术·分级", [(q, m) for _, q, m in ARITH_LADDER_ITEMS]),
          # 「气质·留出」：must=None ⇒ 不进正确率合计，只进行为表 + 并排专表。
          ("气质·留出", [(q, None) for q in VOICE_HELDOUT]),
          ("续写", [(q, None) for q in CONT_PROBES]),
          ("介绍", [(q, None) for q in INTRO_PROBES]),
          ("事实续写", [(q, None) for q in FACT_CONT]),
          ("事实续写·留出", [(q, None) for q in HELDOUT_FACT_CONT]),
          # ⚠️ 这里**不能**直接放 LIKE_HELDOUT：那个是 (题面, 主语) 对，
          #    而 GROUPS 的第二个元素是 must（命中词列表）。塞进去会让 must 变成字符串，
          #    判分时 `any(x in text for x in must)` 就变成逐字符匹配 —— 静默全判对。
          ("锚定", [(q, None) for q, _ in LIKE_HELDOUT]),
          # ⚠️ 标点组天然是「成对」的：每条要在**带标点**和**不带标点**两种题面上各生成一次。
          #    下面这行的第二个元素留着当占位，真正的配对逻辑写在 run_stage 里
          #    （`variant` 字段）。写成 (q, must) 会走进普通的单次生成路径。
          ("标点", [(q, None) for q in PUNCT_PAIRS]))


_ARITH_STRIP = re.compile(r"^\s*(?:等于|是|答[:：]?)?\s*")
_ARITH_TAIL = re.compile(r"\s*[。．.！!？?～~]?\s*$")
#: 竖式答案的收尾：`…；百位 0+0+1=1，写1进0。所以是105。` ⇒ 取 105
_ARITH_FINAL = re.compile(r"所以是\s*(-?\d+)")


def hit_number(text: str, num: str) -> bool:
    """算术判据。**两种形态都得认**：

    1. **裸数字**（查表臂）：`2。` / `等于17。` ⇒ 剥掉前缀与句末标点后必须**完全相等**。
       用包含关系（`num in text`）会送分：底座的胡话 `'1-1=1-2=1…2. 1 1=2…'` 含字符 `2`，
       第一版判据因此把底座判成 5/8。加词边界也不够（那坨胡话里 `2` 前后正好是换行和句点）。
    2. **竖式**（scratchpad 臂）：`…所以是105。` ⇒ 取「所以是」后面那个数比。
       ⚠️ 漏了这条就更糟：竖式输出前面全是一堆过程，**永远不等于**那个数，
       于是**算对了也全判错**。我为此白丢了一整轮的结论 ——
       r14b 在 L1 上 `nr=0` 的输出逐条正确（`所以是27。`/`所以是48。`…8 条全对），
       表里却写 0/8。**尺子不认新格式，看起来就像新方法没用。**
    """
    t = (text or "").strip()
    m = _ARITH_FINAL.search(t)
    if m:
        return m.group(1) == num
    t = _ARITH_TAIL.sub("", _ARITH_STRIP.sub("", t))
    return t == num


def encode(bundle, text: str) -> list[int]:
    if SENTINEL not in text:
        return bundle.encode(text)
    eos = eos_id_for(bundle)
    out: list[int] = []
    for i, part in enumerate(text.split(SENTINEL)):
        if i:
            out.append(eos)
        out.extend(bundle.encode(part))
    return out


@torch.no_grad()
def generate(model, bundle, prompt: str, n: int = 64, no_repeat: int = 3,
             rep_penalty: float = 1.0):
    """与 webchat.py 逐字同款：贪心、硬禁 n-gram、遇 EOS 停、无 EOS 则截到句末标点。"""
    ids = encode(bundle, prompt)
    eos = eos_id_for(bundle)
    x = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    past, out, stop, why = None, [], -1, "full"
    banned = 0
    for step in range(n):
        cur = x[:, -1:] if past is not None else x
        logits, past = model(cur, past)
        logits = logits[:, -1, :].float()
        if rep_penalty and rep_penalty > 1.0:
            #: ⚠️ 这一块是 2026-10-13 从 `webchat.py` **逐字抄过来**的 —— 补它之前，
            #:    本函数的签名里**没有 `rep_penalty`**，于是「网页上看到的」和
            #:    「尺子上量到的」在这一个旋钮上不是同一把尺子：
            #:    归档里所有分数都是 rp=1.0 下的，而网页能拧到 1.15/1.3/1.5。
            #:    实测同题同臂只拧这一个旋钮，四对里四对都是 1.15 更好
            #:    （`_REP_PENALTY_FINDING.md`）。
            #:    默认 1.0 ⇒ 历史分数**逐位可比**，这是硬要求。
            #: 对已出现过的 token 整体降权（HF repetition_penalty 口径）。
            #: 与硬禁 n-gram 是两种互补机制：那个拦「原样重放 N-gram」，
            #: 这个压「已说过的词再说」——对短语级原地转圈有效。
            seen = torch.tensor(sorted(set(ids + out)), dtype=torch.long)
            sel = logits[0, seen]
            logits[0, seen] = torch.where(sel > 0, sel / float(rep_penalty),
                                          sel * float(rep_penalty))
        if no_repeat and no_repeat > 0:
            hist = ids + out
            if len(hist) >= no_repeat:
                tail = tuple(hist[-(no_repeat - 1):])
                for i in range(len(hist) - no_repeat + 1):
                    if tuple(hist[i:i + no_repeat - 1]) == tail:
                        logits[0, hist[i + no_repeat - 1]] = float("-inf")
                        banned += 1
        nxt = logits.argmax(dim=-1, keepdim=True)
        tok = int(nxt.item())
        if tok == eos:
            stop, why = step + 1, "eos"
            break
        out.append(tok)
        x = torch.cat([x, nxt], dim=1)
        if x.size(1) > model.config.block_size:
            x = x[:, -model.config.block_size:]
            past = None
    text = bundle.decode(out)
    cut = max(text.rfind(c) for c in ENDERS)
    if why != "eos" and cut >= 0:
        text, why = text[: cut + 1], "enders"
    return text, {"n_tokens": len(out), "stop_pos": stop, "stop_why": why,
                  "banned_hits": banned}


def run_stage(name: str, path: str, n: int, device: str) -> dict:
    ck = path if pathlib.Path(path).is_file() else str(REPO / path)
    model, meta = PT.load_ckpt(ck, device)
    bundle = resolve_tokenizer(meta)
    print(f"\n{'='*72}\n[{name}]  {pathlib.Path(ck).name}  "
          f"val_bpb={meta.get('val_bpb')}  tok={meta.get('tokenizer_name')}  "
          f"EOS={eos_id_for(bundle)}（推导自 vocab {bundle.vocab_size}/"
          f"{getattr(bundle, 'model_vocab_size', '?')}）\n{'='*72}",
          flush=True)
    rows = []
    for group, items in GROUPS:
        for q, must in items:
            prompt = TPL.get(group, "问：{q}\n答：").format(q=q)
            t0 = time.time()
            # ⚠️ 算术组必须走**另一套解码**，否则测出来的不是模型能力而是解码器的锅：
            #   · `no_repeat=0`：竖式模板 `写{w}进{c}` 高度重复，3-gram 硬禁会拦正解。
            #     实测 r14b 在 nr=3 下 29/80 条输出被改坏、均命中 2.1（其余组 0.53），
            #     L1 从 8/8 掉到 0/8 —— 那是硬禁在破坏，不是模型不会。
            #   · `n=384`：竖式长度随档位涨 —— 三位加 ≈57 token，
            #     **两位数相乘 ≈210 token**（三个零件串起来）。判据要整体匹配，
            #     截断在最终答案之前就等于判错（第一版探针用 n=32，全是假数字）。
            #     宁可多开，短答案遇到 EOS 会自己停。
            _arith = group.startswith("算术")
            text, m = generate(model, bundle, prompt,
                               n=max(n, 384) if _arith else n,
                               no_repeat=0 if _arith else 3)
            forbid = list(FORBID_NAMES) if group in FORBID_GROUPS else None
            # 「锚定」组带的是主语词：判分看输出有没有锚在它上面（与 _verify_like.py 同口径）
            anchor = dict(LIKE_HELDOUT).get(q) if group == "锚定" else None
            # 「标点」组：同一条再跑一次「剥掉句末标点」的形态，记两版是否**逐字一致**。
            # 判据是不变性，不是答对 —— 两种写法给出不同答案就是没学会这个不变性。
            variant_text, same = None, None
            variant = q.rstrip(PUNCT_TAIL) if group == "标点" else None
            if variant and variant != q:
                variant_text, _ = generate(model, bundle, f"问：{variant}\n答：",
                                           n=n, no_repeat=3)
                same = (variant_text == text)
            m |= {"group": group, "q": q, "out": text, "must": must,
                  "forbid": forbid, "anchor": anchor, "variant": variant,
                  "variant_text": variant_text, "same": same,
                  "num": must[0] if (group.startswith("算术") and must) else None,
                  "level": ARITH_LADDER_LEVEL.get(q) if group == "算术·分级" else None,
                  "sec": round(time.time() - t0, 2)}
            rows.append(m)
            flag = "OK " if m["stop_why"] == "eos" and m["n_tokens"] > 0 else "   "
            hit = ""
            if must:
                if group.startswith("算术"):
                    # 走整体匹配判据，不用子串 —— 见 hit_number 的说明
                    hit = ("  ✅命中" if hit_number(text, must[0])
                           else f"  ❌没中（要 {must[0]}，但数值错了）")
                else:
                    hit = "  ✅命中" if any(x in text for x in must) else "  ❌没中"
            if forbid:
                bad = [x for x in forbid if x in text]
                hit = "  ✅无穿帮" if not bad else f"  ❌穿帮 {bad}"
            if anchor:
                need = min(2, len(set(anchor)))
                shared = set(anchor) & set(text)
                hit = ("  ✅锚定" if len(shared) >= need else
                       f"  ❌没锚定（与{anchor!r}只共 {len(shared)} 字，需 {need}）")
            if variant is not None and variant != q:
                hit = ("  ✅两种写法一致" if same else f"  ❌不一致 → {variant_text!r}")
            print(f"{flag}[{group}] {q}\n      → {text!r}{hit}\n"
                  f"      停因 {m['stop_why']}  token {m['n_tokens']}  "
                  f"命中 {m['banned_hits']}  {m['sec']}s", flush=True)
    n_eos = sum(1 for r in rows if r["stop_why"] == "eos")
    n_empty = sum(1 for r in rows if r["n_tokens"] == 0)
    graded = [r for r in rows if r["must"]]
    # ⚠️ 算术组必须走词边界判据：单数字 + 子串匹配会把胡话判成对的（底座 5/8 就是假的）。
    #    历史 exam*.json 里的 `correct` 是用旧判据算的，别拿它跟新数据并排。
    n_ok = sum(1 for r in graded
               if (hit_number(r["out"], r["must"][0])
                   if str(r.get("group", "")).startswith("算术")
                   else any(x in r["out"] for x in r["must"])))
    # 「秋裤」冒出几条 —— 用户 2026-10-10 反馈「穿秋裤这个怎么调低点」，
    # 所以这件事必须有可比的数，而不是靠感觉说「好像少点了」。
    # 「事实续写」组：干净 = 输出里一个「陈深宇宙」的名字都没有。这是那张截图的机械化度量。
    fc = [r for r in rows if r.get("forbid")]
    n_fc_clean = sum(1 for r in fc if not any(x in r["out"] for x in r["forbid"]))
    an = [r for r in rows if r.get("anchor")]
    n_anchor = sum(1 for r in an
                   if len(set(r["anchor"]) & set(r["out"])) >= min(2, len(set(r["anchor"]))))
    # 「标点」组：两种写法逐字一致 = 学会了标点不变性。n_punct 只数真正跑了两版的。
    pu = [r for r in rows if r.get("same") is not None]
    n_punct = sum(1 for r in pu if r["same"])
    n_qiuku = sum(1 for r in rows if "秋裤" in r["out"])
    summ = {"n": len(rows), "n_eos": n_eos, "n_empty": n_empty,
            "graded": len(graded), "correct": n_ok, "n_qiuku": n_qiuku,
            "fact_cont_n": len(fc), "fact_cont_clean": n_fc_clean,
            "anchor_n": len(an), "anchor_ok": n_anchor,
            "punct_n": len(pu), "punct_same": n_punct,
            "mean_hits": round(sum(r["banned_hits"] for r in rows) / len(rows), 2),
            "eos_rate": round(n_eos / len(rows), 4)}
    # 按组给「行为指标」：回避率 + 平均字数。用户关心的那件事（它老拿一句话回避、
    # 问它介绍点什么它说不出话）**没法用关键词判对错**，只能用这两个数。
    per_group = {}
    for g in {r["group"] for r in rows}:
        gs = [r for r in rows if r["group"] == g]
        per_group[g] = {
            "n": len(gs),
            "mean_chars": round(sum(len(r["out"]) for r in gs) / len(gs), 1),
            "n_refuse": sum(1 for r in gs if REFUSE_RE.search(r["out"])),
            "eos": sum(1 for r in gs if r["stop_why"] == "eos"),
        }
    summ["per_group"] = per_group
    print(f"\n[{name}] 汇总 {json.dumps(summ, ensure_ascii=False)}", flush=True)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {"stage": name, "ckpt": str(ck), "val_bpb": meta.get("val_bpb"),
            "summary": summ, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser(description="250M SFT 阶梯验收（基线同款尺子）")
    p.add_argument("--stage", action="append", required=True, help="name=/path/to.pt")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {"n_tokens_budget": a.n, "no_repeat": 3, "greedy": True, "stages": {}}
    for spec in a.stage:
        name, _, path = spec.partition("=")
        if not (pathlib.Path(path).is_file() or (REPO / path).is_file()):
            print(f"[{name}] 缺 checkpoint，跳过：{path}", flush=True)
            continue
        res["stages"][name] = run_stage(name, path, a.n, a.device)
        out = pathlib.Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1),
                       encoding="utf-8", newline="\n")
    print(f"\n→ {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
