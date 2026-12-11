# v8g 各桶台账（2026-12-05）

> 对象：`corpus-v2-full-v8g`（002 上正在训练的 v8g）；15 个 profile / 总权重 12.50B。
> 抽样：每桶随机 8 个分片、最多 300 篇文档；指标为样本统计。质量分是**内部定性分**（10 分制，见文末），不是 benchmark。

## 总表

| 桶 | 权重B | 数据B | epoch | 分片 | p50 tok | CJK | junk | 重复率 | 质量分 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `new_zh` | 6.422 | 10.0 | 0.64 | 20 | 825 | 0.865 | 0.00000 | 0.0000 | **10** |
| `new_foreign_code` | 1.2 | 1.201 | 1.0 | 13 | 863 | 0.0 | 0.00028 | 0.0033 | **8.0** |
| `replay_en` | 0.8 | 12.527 | 0.06 | 17 | 591 | 0.0 | 0.00006 | 0.0000 | **9.0** |
| `replay_code` | 0.8 | 9.302 | 0.09 | 44 | 1487 | 0.0 | 0.00014 | 0.0367 | **7.0** |
| `new_foreign_en` | 0.68 | 0.682 | 1.0 | 4 | 431 | 0.0 | 0.00000 | 0.0000 | **10** |
| `replay_zh` | 0.5 | 1.725 | 0.29 | 36 | 418 | 0.713 | 0.00007 | 0.0000 | **10** |
| `new_foreign_math` | 0.49 | 0.492 | 1.0 | 5 | 3010 | 0.001 | 0.00000 | 0.0000 | **10** |
| `new_encyclopedia` | 0.4 | 0.739 | 0.54 | 19 | 270 | 0.743 | 0.00012 | 0.0000 | **10** |
| `replay_math` | 0.4 | 1.689 | 0.24 | 19 | 6285 | 0.0 | 0.00000 | 0.0000 | **9.0** |
| `extra_knowledge` | 0.3 | 0.3 | 1.0 | 2 | 1353 | 0.793 | 0.00001 | 0.0000 | **10** |
| `instr` | 0.2 | 0.2 | 1.0 | 1 | 1172 | 0.0 | 0.00003 | 0.0000 | **9.0** |
| `table_rag` | 0.12 | 0.411 | 0.29 | 46 | 92 | 0.374 | 0.00000 | 0.0000 | **10** |
| `agent_traj` | 0.1 | 0.38 | 0.26 | 39 | 277 | 0.185 | 0.00000 | 0.0000 | **10** |
| `extra_zh_story` | 0.05 | 0.099 | 0.51 | 1 | 531 | 0.792 | 0.00006 | 0.0000 | **10** |
| `new_behavior` | 0.038 | 0.039 | 0.98 | 1 | 141 | 0.764 | 0.00006 | 0.0000 | **10** |

## 分桶详情
### `new_zh` — 主粮中文

- 权重 **6.422B** / 数据 **10.0B** / epoch **0.64** / 分片 20
- 抽样 300 篇：p10/p50/p90 token = **467/825/1862**，CJK **0.865**，junk **0.00000**，重复 **0.0000**
- 用途/来源：Ladder 10B 中文知识/新闻/网页精选，去重清洗后按 6.422B 抽样（0.64 epoch）。教中文知识、百科常识与规范表达。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：在中国共产党成立一百周年的重要历史时刻,在"两个一百年"奋斗目标历史交汇点的重大历史关头召开的党的十九届六中全会,审议通过的"中共中央关于党的百年奋斗重大成就和历史经验的决议"(以下简称"决议"),是中国共产党百年历史上的第三个历史决议."决议"同党的前两个决议既一脉相承又与时俱进,是一篇闪耀着马克思主义真理光辉的纲领性文献,是新时代坚持和发展中国特色社会主义的政治宣言,是团结一致实现中华民族伟大复兴的行动指南,具有重大深远的历史意义.
> 马克思主义不是教条,而是指导人类认识世界,改造世界的科学指南和方法.马克思主义具有的科学性,真理性,人民性,实践性,开放性和时代性等基本特征决定了马克思主义在指导中国革命,建设,改革过程中,必然要与中国的现实国情,时代特征相结合,实现马克思主义的中国化,也就是中国化的马克思主义."决议"遵循辩证唯物主义和历史唯物主义基本原理,在梳理党的百年奋斗征程中,就马克思主义的鲜明特征在中国大地如何充分彰显
>
> 片段 2：4月1日上午,日本内阁官房长官菅义伟在记者会上宣布日本的新年号为"令和",新年号将从皇太子德仁即位为新天皇的5月1日零时正式启用.年号对于中国人来说已是久远的往事,但对日本人来说,却是生活中的重要一部分,经常用到,改元因此在日本社会广受关注.当天日本各大电视台都推出了"新年号特别节目","读卖新闻""朝日新闻""每日新闻"等大报也都发了号外.
>   日本此次改元的看点很多,日本媒体报道称,此次改元创造了多项第一,日本宪政史上首次因天皇"生前退位"而进行的改元;首次在新天皇即位前,由现任天皇签署政令公布新年号等等.但在笔者看来,最值得关注的莫过于此次改元一改自"大化"以来延续了1300多年,年号均出自中国典籍的传统,年号"令和"首次出自日本古籍"万叶集",此举标志着安倍政府主导的战略自主又向前迈进了一步.
>   摆脱战后体制,实现"国家正常化"是安倍的政治理想.2012年再度上台执政后,安倍政府在维护日美同盟框架的同时,在经贸,安保,
>
> 片段 3：2021年2月1日,驻老挝大使姜再冬往见老挝党中央政治局委员,外交部长沙伦赛,全面介绍习近平主席在世界经济论坛"达沃斯议程"对话会上的特别致辞,并就中老携手维护多边主义,推动构建人类命运共同体交换意见.
> 姜再冬表示,过去一年,世界疫情与百年变局相互交织,人类经历史上罕见多重危机,比任何时候都更加需要团结合作,同舟共济,但有的国家顽固抱持冷战思维和意识形态偏见,大搞单边主义和强权政治,蓄意将疫情污名化,政治化,严重破坏国际秩序,践踏国际正义,损害人类福祉.在世界处于十字路口的关键时刻,习近平主席应邀发表重要致辞,针对时代课题提出中国方案,那就是"让多边主义的火炬照亮人类前行之路".
> 姜再冬指出,我们要坚持开放包容,维护多边贸易体制,建设开放型世界经济,不搞封闭排他,反对动辄脱钩断供制裁;坚持国际法则,维护以联合国为核心的国际体系,以国际法为基础的国际秩序,不搞唯我独尊,反对恃强凌弱和以多边主义之名行单边主义之实;坚持协商合作,提倡
>

### `new_foreign_code` — 新代码

- 权重 **1.2B** / 数据 **1.201B** / epoch **1.0** / 分片 13
- 抽样 300 篇：p10/p50/p90 token = **413/863/1851**，CJK **0.000**，junk **0.00028**，重复 **0.0033**
- 用途/来源：codeparrot-clean 的 036–054 共 18 个分片（避开 replay_code 已用段），1.20B token；Python 代码为主，保留 license 头/URL。教代码语法与库用法。
- 质量评分：**8.0/10** — B+（少量 URL/junk/重复），可用

抽样片段：

> 片段 1：# Copyright 2021 The Kubeflow Authors
> #
> # Licensed under the Apache License, Version 2.0 (the "License");
> # you may not use this file except in compliance with the License.
> # You may obtain a copy of the License at
> #
> #      http://www.apache.org/licenses/LICENSE-2.0
> #
> # Unless required by applicable law or agreed to in writing, software
> # distributed under the License is distributed on an "AS IS" BASIS,
> # WITHOUT WAR
>
> 片段 2："""Urls for the Zinnia feeds"""
> from django.conf.urls import url
> from django.conf.urls import patterns
> 
> from zinnia.urls import _
> from zinnia.feeds import LatestEntries
> from zinnia.feeds import TagEntries
> from zinnia.feeds import AuthorEntries
> from zinnia.feeds import CategoryEntries
> from zinnia.feeds import SearchEntries
> from zinnia.feeds import EntryComments
> from zinnia.feeds import EntryPingbacks
> from zinnia.feeds
>
> 片段 3：# Copyright 2015 LinkedIn Corp.
> #
> # Licensed to the Apache Software Foundation (ASF) under one
> # or more contributor license agreements.  See the NOTICE file
> # distributed with this work for additional information
> # regarding copyright ownership.  The ASF licenses this file
> # to you under the Apache License, Version 2.0 (the
> # "License"); you may not use this file except in compliance
> # with the License.  You may obt
>

### `replay_en` — 回放英文

- 权重 **0.8B** / 数据 **12.527B** / epoch **0.06** / 分片 17
- 抽样 300 篇：p10/p50/p90 token = **204/591/1819**，CJK **0.000**，junk **0.00006**，重复 **0.0000**
- 用途/来源：corpus-v21 的 en_edu（FineWeb-Edu 10BT）+ dl_en，12.5B 池按 0.80B 回放，0.06 epoch；防英文遗忘。
- 质量评分：**9.0/10** — A-（轻微模板/长度），可用

抽样片段：

> 片段 1：Formerly St. Mary Assumption in Joliet, Illinois and St. Mary in Chicago and Oak Lawn, Illinois
> The Joliet Parish
> At the beginning of the 20th century, the only Eastern Christian parish in Joliet, Illinois, was St. Nicholas Greek Catholic Church located on Joliet's
> ethnically populated east side. This parish eventually came under the administration of the Russian Orthodox Church. Greek Catholics of Slovak, Rusin and
> 
>
> 片段 2：In the classic Spike Lee film "Do the Right Thing," one of the most powerful scenes occurs after Radio Raheem is choked to death by the police. The scene is a reference to a 1983 incident in New York City where graffiti artist Michael Stewart was apprehended for defacing public property and killed by the arresting officer in a similar manner.
> As in real life, the angry black crowd who witnesses the slaying eventually
>
> 片段 3：Means "against birth" from Greek αντι (anti)
> "against" and γονη (gone)
> "birth, offspring". In Greek legend Antigone was the daughter of Oedipus and Jocasta. King Creon of Thebes declared that her slain brother Polynices was to remain unburied, a great dishonour. She disobeyed and gave him a proper burial, and for this she was sealed alive in a cave.
>

### `replay_code` — 回放代码

- 权重 **0.8B** / 数据 **9.302B** / epoch **0.09** / 分片 44
- 抽样 300 篇：p10/p50/p90 token = **428/1487/5633**，CJK **0.000**，junk **0.00014**，重复 **0.0367**
- 用途/来源：corpus-v21 的 dl_code/dl_code2/code_add，9.3B 池按 0.80B 回放，0.09 epoch；防代码能力回退。
- 质量评分：**7.0/10** — B（重复率偏高/格式噪声），控制权重

抽样片段：

> 片段 1：# -*- coding: UTF-8 -*-
> 
> import os, sys, re, xbmc, xbmcgui, string, time, urllib, urllib2, cookielib
> from utilities import log
> _ = sys.modules[ "__main__" ].__language__
> __scriptname__ = sys.modules[ "__main__" ].__scriptname__
> __addon__ = sys.modules[ "__main__" ].__addon__
> 
> main_url = "http://www.italiansubs.net/"
> 
> #====================================================================================================
>
> 片段 2："""Create a package to be returned to a client based on a gridset
> 
> Todo:
>      * Move this as necessary
>      * Probably want to split of EML generating code to separate module(s)
> """
> import argparse
> from collections import defaultdict
> import json
> import os
> import zipfile
> 
> from lmpy import Matrix
> 
> from LmCommon.common.lm_xml import tostring
> from LmCommon.common.lmconstants import LMFormat, MatrixType, ENCODING
> from LmS
>
> 片段 3：#!/usr/bin/env python3
> #
> #  Copyright (c) 2016, The OpenThread Authors.
> #  All rights reserved.
> #
> #  Redistribution and use in source and binary forms, with or without
> #  modification, are permitted provided that the following conditions are met:
> #  1. Redistributions of source code must retain the above copyright
> #     notice, this list of conditions and the following disclaimer.
> #  2. Redistributions in binary form
>

### `new_foreign_en` — 新英文

- 权重 **0.68B** / 数据 **0.682B** / epoch **1.0** / 分片 4
- 抽样 300 篇：p10/p50/p90 token = **181/431/814**，CJK **0.000**，junk **0.00000**，重复 **0.0000**
- 用途/来源：FineWeb-Edu sample/100BT，4 个 parquet 切词；已与 replay_en 做文档级 sha1 去重（删 28.9% 重复），剩 682M token。教英文教育与科普阅读。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：Tornadoes are the most intense storms on the planet, and they’re never discussed without at least some mention of the term wind shear. Many of us sitting at home, though, have no idea what wind shear is, or if we do, how it affects tornado production.
> What is Wind Shear
> Wind shear, although it might sound complex, is a simple concept. Wind shear is merely the change in wind with height, in terms of wind direction and
>
> 片段 2：In some people, macular degeneration advances so slowly that it has little effect on their vision. But in others, the disease progresses faster and may lead to vision loss. Sometimes only one eye is affected, while the other eye remains free of problems for many years. People with dry macular degeneration in one eye often do not notice any changes in their vision. With one eye seeing clearly, they can still drive, re
>
> 片段 3：Fewer rare sea turtles will die on the swordfish industry's longlines in Hawaii under an agreement between environmental groups and the government. The agreement settles a lawsuit challenging the federal government's plans that would have dramatically increase the number of turtles that could be killed. The Turtle Island Restoration Network, Center for Biological Diversity and KAHEA sued the National Marine Fisheries
>

### `replay_zh` — 回放中文

- 权重 **0.5B** / 数据 **1.725B** / epoch **0.29** / 分片 36
- 抽样 300 篇：p10/p50/p90 token = **178/418/1795**，CJK **0.713**，junk **0.00007**，重复 **0.0000**
- 用途/来源：zhwiki_clean，1.725B 池按 0.50B 回放，0.29 epoch；维基风格中文，含模板标记。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：本期《維基人》有幸請到了中文維基百科的資深管理員WhitePhosphorus（白磷）接受採訪。白磷是一位對站務和技術都頗有研究的管理員，也曾對化學類條目做過不少貢獻。在本訪談中，我們將和他一起談談他的維基歷程、如何寫出好用的小工具，以及一些對新手的建議。
> # 問：您當初開始編輯維基百科的動機是什麼呢？
> #: 答：刚开始是想通过编写条目来强迫自己学习感兴趣的知识的。后来就慢慢地转向对构成这个网站背后的技术感兴趣了。
> # 問：您至今為止最滿意的主編條目是哪一篇？為什麼呢？
> #: 答：很惭愧，很多年没怎么写条目了。目前最满意的仍然是多年前的盐酸。刚好也是盐酸的作用太广泛，受到的研究很多，所以一方面条目会有许多方面的内容可以写，比较系统，其他我主编的条目几乎都只是比较小的领域。当然我在查阅文献上也花了大量的功夫，可以自信地说我加入的每句内容都有提供可靠来源以供查证。
> # 問：您認為在編輯過程中，您最喜歡和最不喜歡的部分是什麼？
> #: 
>
> 片段 2：HMMT 是一年两项的高中数学竞赛。始于1998年 ，HMMT 的竞赛着来自于世界各地。每年第一项比赛是11月份在马萨诸塞州剑桥市的哈佛大学举行的秋季比赛，所谓称 HMMT November。第二项比赛是2月份在马萨诸塞州剑桥市的麻省理工学院举行的春季比赛，所谓称 HMMT February 。写题、举办、协调等是由于在哈佛大学和麻省理工的 HMMT 学生集团执行的。
> 
> 命名
> HMMT 最初作为 Harvard-MIT Mathematics Tournament（哈佛麻省理工联合数学竞赛）开始，至今仍被数学界的许多人经常这样称呼。2019 年，为了满足哈佛大学和麻省理工学院提出的要求，此组织更名为 HMMT。
> 
> 比赛形式
> 下表总结秋季竞赛于春季竞赛的异同。最新的比较在HMMT 网站 上。
> 
> 
> 个人考试简介
> 秋季个人考试题目含广义考试（General）和主题考试（Theme）。春季个人考试题目含代数与数学理论考试（Algebra
>
> 片段 3：主編語
> （Kuon）
> 
> 首先，是想給大家說一句對不起！因為各種事情的耽擱，本期《維基人》在兩年之後才刊出。
> 
> 本期在體例上，依舊大體沿用上期的結構，包含了社群相關新聞、面向新人的「指南針」、重拾過去回憶的「鑑往知來」，對優秀維基人的訪問欄目，以及展現百家觀點的「維基評述」。在採納優質稿件的基礎上，同樣有幸邀請到了優秀的維基人為本刊供稿，在此，我們想要對為本期出刊灑下汗水的大家致以誠摯的謝意，同時歡迎大家繼續踊躍投稿。
> 
> 因為編輯團隊的時間有限，本刊的編輯過程中，倉促不周之處在所難免。如果大家對本刊有任何意見或建議，請不吝賜教！
> 
> （Eric Liu）
> 
> 拖稿如此之久，幾近磨光《維基人》僅餘的關注度與信譽，我想已不必再重申個人對社群及編輯團隊其他成員的無盡歉意及愧疚。
> 
> 個人從不輕忽耶葉爺所託付《維基人》一切的沈重。惟自有幸膺任管理員為社群服務以來，站務工作接續不斷，又每每作為普通參與者捲入條目編輯爭議及重大政策紛爭中；加之以現實
>

### `new_foreign_math` — 新 CoT 数学

- 权重 **0.49B** / 数据 **0.492B** / epoch **1.0** / 分片 5
- 抽样 300 篇：p10/p50/p90 token = **1570/3010/4476**，CJK **0.001**，junk **0.00000**，重复 **0.0000**
- 用途/来源：nvidia/OpenMathReasoning 的 cot 分片 000–025，problem + 完整推理链（去掉 <think> 标签），492M token；教数学推理过程。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：问题：
> Provide an example of a continuous function \( f:[0,1] \rightarrow \mathbb{R} \) such that \( f(f(x)) = x^2 \).
> 
> 解答：
> Okay, so I need to find a continuous function f from [0,1] to the real numbers such that when you apply f twice, you get x squared. Hmm, that seems a bit tricky. Let me start by breaking down what the problem is asking.
> 
> First, f is a function that takes any number between 0 and 1 and maps it to a 
>
> 片段 2：问题：
> Solve the following quadratic equation by factorization:
> 
> \[
> \frac{x-a}{x-b} + \frac{x-b}{x-a} = \frac{a}{b} + \frac{b}{a}
> \]
> 
> 解答：
> Okay, let's see. I need to solve this quadratic equation by factorization. The equation is:
> 
> \[
> \frac{x - a}{x - b} + \frac{x - b}{x - a} = \frac{a}{b} + \frac{b}{a}
> \]
> 
> Hmm, alright. So, first, I should probably find a common denominator for the left side so I can combine those two f
>
> 片段 3：问题：
> In which bracket does the number 2009 first appear in the sequence of brackets $(1), (1,3,5,7), (1,3,5,7,9,11,13,15,17), \ldots$?
> 
> 解答：
> Okay, so I need to figure out in which bracket the number 2009 first appears in this sequence of brackets. Let me try to understand the pattern here. The first bracket is (1). The second bracket is (1, 3, 5, 7). The third bracket is (1, 3, 5, 7, 9, 11, 13, 15, 17), and so on. Hmm,
>

### `new_encyclopedia` — 百科

- 权重 **0.4B** / 数据 **0.739B** / epoch **0.54** / 分片 19
- 抽样 300 篇：p10/p50/p90 token = **97/270/1326**，CJK **0.743**，junk **0.00012**，重复 **0.0000**
- 用途/来源：中文百科 dump 的清洗分桶（0.739B 数据），条目式短文档，教事实性知识。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：江东郡 (战国)
> 
> 江东郡，又称吴郡，中国古郡名。
> 
> 战国时期楚国的宣王十五年（前335年）设立，大约位于钱塘江以西的越国故地，为楚灭越之后设立，治所在吴越故都姑苏。其可能辖境为东至于海，包括今天的苏南、浙西以及皖南地区，曾是战国四公子之一的春申君封地，盐业较为发达。但近年来学界对该郡是否存在表示怀疑。
> 
> 参考资料
> 
> 楚國的郡
> 江苏的郡
> 安徽的郡
> 浙江的郡
> 前4世纪建立的行政区划
>
> 片段 2：滄浪三傑
> 
> 「滄浪三傑」指的是民國時代私立蘇州美術專科學校（合併為今南京藝術學院）的三位創辦人，顏文樑（1893－1988）、朱士傑（1900－1990）和胡粹中（1900—1975）。該校師生把顏、胡、朱三姓聯起來，用吳音稱之為「眼烏珠」。他們三人被公認是中國現代美術的奠基者及啟蒙者。
> 
> 簡介 
> 三人自小跟隨顏文樑的父親顏純生學習國畫。
> 
> 1922年，顏文樑與朱士傑和胡粹中共同創建蘇州美術專科學校。那時顏文樑三十歲，而胡與朱則均是二十三歲的青年。 
> 
> 1927年，建立蘇州美術館。同年，在滄浪亭東側興建羅馬大樓校舍。
> 
> 顏文樑 
> 顏文樑於1928年前往法國巴黎高等美術專科學校學習，並於1929年以在法國留學前創作的粉筆畫《廚房》參加了1929年的法國秋季沙龍展並獲獎，是華人的油畫作品首次在國際上得獎。
> 
> 1932年回國後歷任蘇州美專校長、中央大學美術系主任、浙江美術學院副院長及中央美術學院教授等職務。
> 
> 朱士傑 
> 朱士傑多才多藝
>
> 片段 3：長牙大天牛
> 
> 長牙大天牛（學名： 英文名：Sabertooth longhorn beetle），或称巨顎大天牛、長夾大天牛、巨顎天牛，其長度與泰坦大天牛（Titanus giganteus）相當，兩者並列世界第二長的甲蟲（僅次於長戟大兜蟲），是世界上最大的甲蟲之一。
> 
> 栖息地
> 它們分布哥倫比亞的雨林、厄瓜多爾、祕魯、玻利維亞、圭亞那和巴西。
> 
> 形态
> 已發現的長牙大天牛標準長度平均大約17公分長，其中其巨大的大顎佔身長極大比例（雄性的平均長度不包括大顎僅有13公分－14公分，雌性則為10公分－11公分）。泰坦大天牛最大的長度16.7公分，有的雄性长戟大兜虫的长度最長約18.1公分，但它有很长的尖角，而長牙大天牛的體型和长戟大兜虫一樣都小於泰坦大天牛。
>  
> 長牙大天牛的幼蟲會鑽入腐朽的木中，形成寬10公分的孔洞和1公尺長的通道。長牙大天牛的幼蟲非常的大，可長達21公分，對於甲蟲幼蟲的顏色來說通常是白色，但是它們的幼蟲是褐色的。《國
>

### `replay_math` — 回放数学

- 权重 **0.4B** / 数据 **1.689B** / epoch **0.24** / 分片 19
- 抽样 300 篇：p10/p50/p90 token = **859/6285/12583**，CJK **0.000**，junk **0.00000**，重复 **0.0000**
- 用途/来源：replay_math_dedup2（19 片，已删 cot_math 0004–0006 整片重复），1.689B 池按 0.40B 回放，0.24 epoch。
- 质量评分：**9.0/10** — A-（轻微模板/长度），可用

抽样片段：

> 片段 1：<|begin_of_thought|>
> 
> Okay, I need to solve this programming problem. Let's read the problem carefully and understand what's required.
> 
> So, the problem is about a street divided into n parts. Each part has a road width s_i and a lawn width g_i. The mayor wants to demolish some of the lawn (x_i) in each part, such that the new road width s'_i is s_i + x_i. The goal is to maximize the total x_i, but with the constraint
>
> 片段 2：<|begin_of_thought|>
> 
> Okay, let's see. The problem is to find the minimum radius d such that all lanterns together light up the entire street. The street is from 0 to l, and each lantern covers a radius d. So, how to approach this?
> 
> Hmm. So the key here is that the entire street must be covered by the union of the intervals [a_i - d, a_i + d] for all lanterns. The minimum d would be the smallest value where this is t
>
> 片段 3：<|begin_of_thought|>
> 
> Okay, let's tackle this problem. So the task is to process a series of username changes where each change involves deleting the p-th occurrence of a character c from the current username. The initial username is t, which is k copies of s. Then, after applying all n operations, we need to output the final username.
> 
> Hmm. Let's break down the problem. First, the initial string t is s repeated k ti
>

### `extra_knowledge` — 知识补充

- 权重 **0.3B** / 数据 **0.3B** / epoch **1.0** / 分片 2
- 抽样 300 篇：p10/p50/p90 token = **583/1353/1846**，CJK **0.793**，junk **0.00001**，重复 **0.0000**
- 用途/来源：v6d 的 extra_knowledge，0.300B，1.0 epoch；补充常识与领域知识。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：中华人民共和国各省级行政区人口密度列表
> 以下中華人民共和國各个一级行政区根据人口密度的排名-{表}-。资料是利用中国省级行政区面积列表及中国省级行政区人口列表的资料所计算出的。单位是「每平方公里人數」。
> 
> 人口密度：
> 澳门特别行政区 - 20,766
> 香港特别行政区 - 6,755
> 上海市 – 2,975
> 北京市 – 1,334
> 天津市 – 1,163
> 江苏省 – 795
> 广东省 – 701
> 山东省 – 643
> 浙江省 – 612
> 河南省 – 600
> 安徽省 – 435
> 河北省 – 395
> 重庆市 – 389
> 福建省 – 335
> 湖南省 – 313
> 湖北省 – 311
> 辽宁省 – 287
> 海南省 – 286
> 江西省 – 271
> 山西省 – 223
> 贵州省 – 219
> 广西壮族自治区 – 211
> 陕西省 – 192
> 四川省 – 172
> 宁夏回族自治区 – 139
> 吉林省 – 126
> 云南省 – 123
> 黑龙江省 – 70.4
> 甘肃
>
> 片段 2：區域地理學的注意力亦有放在區域化（regionalization）上，包括適合的方法把空間分界成為區域。
> 
> 區域地理學亦被認為是研究地理科學的必然方式（類似計量革命或批判地理學），詳細參見地理學歷史。
> 
> 相關範疇 
>  城市規劃，區域規劃（regional planning）及空間規劃（spatial planning）：利用地理科學幫助決定如何發展（或是不發展）土地去滿足特定條件，例如安全、美觀、經濟機會、保護建築或自然遺產等等。城市、城鎮及區域規劃可以被視為應用地理學。
> 
>  区域科学：區域學在1950年代由沃爾特·艾薩德（Walter Isard）帶領而冒起，它提供一個更為以數據及分析作基礎的方法去面對地理學問題，而不是傳統地理學上以描述的趨向去面對。區域學包含的知識中空間向度（spatial dimension）扮演重要的角色，例如區域經濟學、資源管理（resource management）、區位理論、城市規劃、區域規劃、
>
> 片段 3：非金属矿产地质学
>  石油地质学
>  煤地质学
>  找矿勘探地质学
>  
>  其他
>  地球物理勘探
>  地球化学勘查
>  矿业工程
>  数学地质学
>  第四纪地质学
>  冰川地质学（古冰川学）
>  宇宙地质学（空间地质学）
>  构造地质学
>  海洋地质学
>  地震地质学
>  火山地质学
>  前寒武纪地质学
>  农业地质学
>  动力地质学
>  实验地质学
>  野外地质学
>  
>  月質學
>  军事地质学
>  轨道地质学
>  地层地质学
>  海底地质学
>  地表地质学
>  工程地质学
> 
> 经典著作 
>  地质学原理（可以作为地质学例证的地球与它的生物的近代变化）
> 
> 参考文献
> 
> 引用
> 
> 来源 
> 
>  网站
>  中国地质大学 课件资源网
> 
> 外部链接
> 
> 参见 
> 
>  地球科学
>  地质学史
>  地質工程
>  地球物理学
> 
> 地球科学分支
>

### `instr` — 指令种子

- 权重 **0.2B** / 数据 **0.2B** / epoch **1.0** / 分片 1
- 抽样 300 篇：p10/p50/p90 token = **645/1172/2082**，CJK **0.000**，junk **0.00003**，重复 **0.0000**
- 模板命中率：**1.00**（结构化桶，模板是预期特征）
- 用途/来源：v6d 的 instr，user:/assistant: 纯文本角色标记，0.200B，1.0 epoch；教基础指令形态。
- 质量评分：**9.0/10** — A-（轻微模板/长度），可用

抽样片段：

> 片段 1：user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3.0+ Turbo 2.0+, Mobilia 5.0+). What theme version am I using?
> On your Collections pages & Featured Collections sections, you can easily show the secondary image of a product on hover by enabling one of the theme's built-in settings!
> Your Collection pages & Featured Collections sections will now display the secondary produc
>
> 片段 2：user: Which famous landmarks should I visit in London, beyond the usual ones?
> assistant: 1. Leadenhall Market - a beautiful indoor market with stunning Victorian architecture, also used as a filming location in the Harry Potter films.
> 
> 2. St. Dunstan in the East - a ruined church in the middle of the city that has been turned into a beautiful public garden.
> 
> 3. The Monument - a 202-foot-tall column commemorating the 
>
> 片段 3：user: Write a comprehensive blog post of at least 1000 words about the top 10 most eco-friendly cities in the world and their renewable energy initiatives. Use a formal and informative tone, and include statistics, case studies, and expert opinions to support your claims. Make sure to cover various aspects of sustainability, such as public transportation, waste management, green buildings, and carbon emissions reduct
>

### `table_rag` — 表格 RAG

- 权重 **0.12B** / 数据 **0.411B** / epoch **0.29** / 分片 46
- 抽样 300 篇：p10/p50/p90 token = **80/92/118**，CJK **0.374**，junk **0.00000**，重复 **0.0000**
- 模板命中率：**1.00**（结构化桶，模板是预期特征）
- 用途/来源：table_rag_clean，表格问答与 CSV 聚合（“表N：”模板），0.120B，0.29 epoch；只维护表格格式。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：表1：产品库存（单位：件）
> 项目,库存
> 电机,45
> 垫片,16
> 阀门,53
> 螺丝,59
> 
> 库存最小的一项是多少件？
> 
> 逐行比较：电机=45，垫片=16，阀门=53，螺丝=59。最小是 垫片 的 16。
> 
> 16
> 
> 表1 第2行「垫片,16」
>
> 片段 2：表1：物料重量
> 项目,重量
> 项目1,31kg
> 项目2,51kg
> 项目3,44kg
> 项目4,84kg
> 项目5,43kg
> 项目6,26kg
> 
> 这6项总重量是多少 kg？
> 
> 把重量列相加：31+51+44+84+43+26 = 279。
> 
> 279
> 
> 表1「重量」列合计
>
> 片段 3：表1：门店营收（单位：万元）
> 项目,营收
> 东店,342
> 北店,543
> 南店,204
> 新区店,480
> 
> 营收最大的一项是哪个？是多少万元？
> 
> 逐行比较：东店=342，北店=543，南店=204，新区店=480。最大是 北店 的 543。
> 
> 543
> 
> 表1 第2行「北店,543」
>

### `agent_traj` — Agent 轨迹

- 权重 **0.1B** / 数据 **0.38B** / epoch **0.26** / 分片 39
- 抽样 300 篇：p10/p50/p90 token = **261/277/307**，CJK **0.185**，junk **0.00000**，重复 **0.0000**
- 模板命中率：**1.00**（结构化桶，模板是预期特征）
- 用途/来源：v6d 的 agent_traj，DSH 工具调用轨迹（【任务】/【第N步】/【观察】模板），0.100B，0.26 epoch；只维护工具格式。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：【任务】分别读取 p.txt 和 b.txt，比较其中的数字，把较大的写入 out/big.txt 并回答。
> 【第1步】
> 思考：分别读取 p.txt 和 b.txt。
> 调用：{"tool": "read_file", "args": {"path": "p.txt"}}
> 【观察】{"ok": true, "path": "p.txt", "content": "甲组 13 人。\n"}
> 【第2步】
> 思考：再读 b.txt。
> 调用：{"tool": "read_file", "args": {"path": "b.txt"}}
> 【观察】{"ok": true, "path": "b.txt", "content": "乙组 47 人。\n"}
> 【第3步】
> 思考：13 与 47 比较，较大的是 47，写入 out/big.txt。
> 调用：{"tool": "write_file", "args": {"path": "out/big
>
> 片段 2：【任务】读取 data/expenses.csv，求金额的最小的一笔，写入 out/result.txt 并回答。
> 【第1步】
> 思考：先读取文件，拿到全部行。
> 调用：{"tool": "read_file", "args": {"path": "data/expenses.csv"}}
> 【观察】{"ok": true, "path": "data/expenses.csv", "content": "项目,金额\n人事,27\n生产,177\n法务,243\n采购,196\n行政,208\n市场,282\n"}
> 【第2步】
> 思考：逐项比较「金额」列，人事 是 27，它是最小值。
> 调用：{"tool": "write_file", "args": {"path": "out/result.txt", "content": "27"}}
> 【观察】{"ok": true, "path": "out/result.txt", "byte
>
> 片段 3：【任务】读取 data/stat.csv，统计预算大于 80 的项目有几个，写入 out/count.txt 并回答。
> 【第1步】
> 思考：先读取文件，拿到全部行。
> 调用：{"tool": "read_file", "args": {"path": "data/stat.csv"}}
> 【观察】{"ok": true, "path": "data/stat.csv", "content": "部门,预算\n人事部,96\n行政部,140\n财务部,200\n研发部,43\n市场部,35\n"}
> 【第2步】
> 思考：数「预算」列中大于 80 的行：人事部=96、行政部=140、财务部=200，共 3 个。
> 调用：{"tool": "write_file", "args": {"path": "out/count.txt", "content": "3"}}
> 【观察】{"ok": true, "path": "out/count.txt"
>

### `extra_zh_story` — 知乎长文

- 权重 **0.05B** / 数据 **0.099B** / epoch **0.51** / 分片 1
- 抽样 300 篇：p10/p50/p90 token = **169/531/1161**，CJK **0.792**，junk **0.00006**，重复 **0.0000**
- 用途/来源：extra_zh_story_clean：原 extra_empathy 过滤后的知乎问答/个人故事，0.099B，0.05B 权重（0.51 epoch）；内容干净但 loss 偏高（长文体），只留少量。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：如何看待蚂蚁金服OceanBase拿下世界第一，性能超老牌数据库Oracle 100％?
> OceanBase参加tpc测试，获得tpc-c分项总分第一，在舆论届收获大量冷嘲热捧。 由于谦虚内敛的民族特质，人们总是喜欢看到低调的扫地僧，数据库性能测试这个事情，恰恰中国的学术界和产业界都是追赶者，没有扫地僧那样无人能望其项背的实力，商业公关上，却有正常宣传甚至适当美化的需求。 于是，各路不懂行的，以为是上海交大陈进打磨汉芯般的造假，懂行的，则以【堆机器谁不会】【乘着摩尔定律的东风躺赢】嗤之以鼻。 我做的软硬件产品，在一些细分的领域里，超过国外最好的也有好几次，其实也不必跪久了站起来不习惯。你们问我怎么看这个事，我要说，能拿到这个第一，含金量非常高，很多貌似理客中的IT从业人员大大低估了拿这个第一的难度，批评不在点子上，对数据的解读也存在明显的纰漏。同时，阿里这个软件技术能力和Oracle相比还有差距，远远谈不上第一，也更谈不上两倍的
>
> 片段 2：此外，盘柜本身必然有RAID，raid卡一般也带几个G内存缓存的（Oracle方案披露的是x4270m当做盘柜机头，有没有raid卡缓存我没看到），这个也大大缓解了机械硬盘的性能问题 7.阿里是分布式，Oracle是单机的吗？ 不是。表中写了，排名第二的Oracle方案用了RAC集群和分区。排名第四的没有用rac。 这里是OceanBase的主架构师，蚂蚁金服研究员日照的访谈，有很多干货，推荐大家看看： 同时挑个小bug，日照把oracle的硬件成本算错了。 1.Oracle的那个测试，硬件成本没有3000多万美元。Oracle整个方案的硬件、软件授权、三年维护一共才3052万美元，怎么可能硬件就占3000多万美元呢？难道软件和三年维护费才不到52万美元吗，哈哈。日照在另外一段里面也说了oceanbase这个方案硬件价格只占18%，怎么可能Oracle的硬件会占98%？在说这个数字之前应该再仔细核实一下就好啦。问题出在哪里呢，O
>
> 片段 3：2021 年的微软，是否还值得加入？
> 先匿了，bing和bing ads的某些组，确实不建议了，wlb不存在的，来的第一天就后悔了。来之前对微软有很强的憧憬，来到我们组之后发现好像跟国内互联网的节奏是一样的，manager没事儿晚上八点多teams上给你发个问号，咱也不知道是啥意思，是嫌走的太早了吗？咱也不知道，咱也不敢问。压力没有比国内小多少，周会一周开两次，各种对进度。晚上九点之后是常事儿。。。。 想追求wlb的同学就不要来bing和bing ads相关的组了，压力比国内互联网还要大，钱比国内还少30%，图个啥呢。不建议来bing和bing ads相关的组，保不齐就踩了个雷。。。 最后如果manager是个女的，而且非常拼的话。。。你可以想一想加入微软的节奏是啥样的了。。。。。
>

### `new_behavior` — 行为格式

- 权重 **0.038B** / 数据 **0.039B** / epoch **0.98** / 分片 1
- 抽样 300 篇：p10/p50/p90 token = **72/141/249**，CJK **0.764**，junk **0.00006**，重复 **0.0000**
- 模板命中率：**0.00**（结构化桶，模板是预期特征）
- 用途/来源：new_ext/bins/new_behavior/toolfmt_new，工具 JSON/格式样本，0.038B，0.98 epoch；低权重维持格式。
- 质量评分：**10/10** — A（干净）

抽样片段：

> 片段 1：资料：
> [1] 公司税务风险管理信息系统数据的记录、 收集、处理、传递和保存应当符合税法和税务风险控制的要 求。 第六章税务档案管理
> 
> 问题：《税务管理制度》里关于「第十条」里，谁负责这件事？
> 答：
> 税务筹划 公司财务负责人：某人员应积极关注和学习各类税 收法规，要认真研究各项税收优惠政策享受条件，在经济业 务发展过程中积极取得享受税收优惠政策所需的各项材料。 公司开展的各类税务筹划，筹划方案实施前应向上级公 司或集团公司财务机构书面备案（电子邮件、纸质报告、OA 公文等）；应定期参加当地中介机构组织的培训、讲座、会 议学习税务筹划案例，提高税务人员的税务筹划意识与筹划 水平。 第四章风险识别、评估与应对
>
> 片段 2：资料：
> [1] 如：1302，1/16，4.5倍，34%，3:1，45万元，500多种，60多万斤，11个月等。• 物理量量值必须使用阿拉伯数字，并正确使用法定计量单位如：300kg、15cm、35℃等。• 部队番号、文件编号、证件号码和其他序号如：38915部队、总3211号、国办发〔2010〕3号文件、T37/T38次快车、HP—3000型电子计算机、90号汽油、维生素B1等。• 表示数字的范围如：3万～8万，不能写成“3～８万”；5%～15%不能写成“5～15%”。（二）使用汉字的情况• 数字作为词素构成定型的词、词组、惯用语、缩略语或具有修辞色彩的语句如：第三世界、第四季度、十一届三中全会、“六五”规划、“一带一路”倡议、“两学一做”
> 
> 问题：《异常事项信息上报及后评价指引（第一版）》里关于「2未启动诉讼前大额坏账计」是怎么规定的？
> 答：
> 资料中没有相关内容。
>
> 片段 3：资料：
> [1] 2.安全和环保问题，我们开了安全工作会，遵照先急后缓，急用先行，各公司要充分到位，严格遵守相关法律法规。一是组织体系要到位，二是专业人员要到位。三是要做好安全方面的预算安排。六、xx总经理讲话1．强调紧抓四季度业务经营，卯足干劲，力争上游，再创佳绩。从目前各公司预算的序时进度完成情况来看，XX企业的业绩较好，但XX企业仍需继续努力。一是要求落实提质增效，加大力度实现业务转型升级，提升资产收益率和利润率；二是要深入剖析预算完成进度滞后的原因，抓紧实现突破和赶超。2．强调重视安全环保问题。目前生产型企业的安全环保及职业健康问题仍是工作重点，各公司要严格遵照国家安全环保规定。一是尽快搭建完善的组织架构体系；
> 
> 问题：《4-象屿集团公文写作规范》里关于「2强调重视安全环保问题目」是怎么规定的？
> 答：
> 2．强调重视安全环保问题。目前生产型企业的安全环保及职业健康问题仍是工作重点，各公司要严格遵照国家安全环保规定。一是尽快搭
>

## 质量分说明

- 10 分起评；junk>0.1% 扣 1、>1% 扣 2；样本重复>0.2% 扣 1、>2% 扣 2；控制字符>0.1% 扣 1；p50<60 或 >4000 扣 1；URL/文档>0.1 扣 1。
- `agent_traj`/`table_rag`/`instr` 的模板命中是**设计特征**，不扣分；`extra_zh_story` 内容干净但属知乎长文体、loss 偏高，权重已降到 0.05B。
- 本台账只抽样 300 篇/桶，真实重复率以子智能体/全量审计为准；v8g 的 code/math/en 新桶已在重启前做过全量文档去重与 EOS 校验。