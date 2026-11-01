# 第 3 遍：跨桶近似去重（2026-10-31）

输入 `buckets_final3/`（76,528 条）→ 输出 `buckets_final4/`（58,767 条）

判据：answer 5-gram Jaccard ≥ 0.85 · prompt ≥ 0.9 · MinHash 32 置换 / 8 带 LSH

| 桶 | 原条数 | 保留 | 删除 |
|---|---|---|---|
| `sft_persona` | 1,532 | 983 | 549 |
| `sft_persona_home` | 48 | 46 | 2 |
| `sft_life_kb_gen` | 1,453 | 1,431 | 22 |
| `sft_recipe` | 202 | 202 | 0 |
| `sft_kb_facts` | 45,219 | 29,806 | 15413 |
| `sft_kb_baike` | 13,316 | 13,307 | 9 |
| `sft_kb_med` | 1,495 | 1,495 | 0 |
| `sft_kb_psy` | 1,500 | 1,498 | 2 |
| `sft_notes` | 1,424 | 1,047 | 377 |
| `sft_notes_html` | 1,134 | 1,088 | 46 |
| `sft_notes_bili` | 391 | 367 | 24 |
| `sft_code_zh` | 684 | 684 | 0 |
| `sft_code` | 4,413 | 4,309 | 104 |
| `sft_debug` | 1,495 | 1,495 | 0 |
| `sft_tool` | 900 | 71 | 829 |
| `sft_creative` | 320 | 1 | 319 |
| `cont_persona` | 627 | 604 | 23 |
| `sft_safety` | 299 | 294 | 5 |
| `sft_life_kb` | 76 | 39 | 37 |

## 跨桶删除 top10

| 保留桶 ← 删除桶 | 条数 |
|---|---|
| `sft_kb_facts` ← `sft_kb_facts` | 15413 |
| `sft_tool` ← `sft_tool` | 777 |
| `sft_persona` ← `sft_persona` | 549 |
| `sft_notes` ← `sft_notes` | 377 |
| `sft_creative` ← `sft_creative` | 302 |
| `sft_code_zh` ← `sft_code` | 93 |
| `sft_persona` ← `sft_tool` | 52 |
| `sft_life_kb` ← `sft_life_kb` | 24 |
| `sft_notes_html` ← `sft_notes_bili` | 24 |
| `sft_notes_html` ← `sft_notes_html` | 24 |

## 桶内模板 top15（只统计，不删）

| 桶 | 模板前 24 字 | 条数 |
|---|---|---|
| `sft_code` | `问：用Python解答这道LeetCode题，只` | 4309 |
| `sft_kb_facts` | `问：公元前#年属于哪个朝代？答：` | 1100 |
| `sft_kb_facts` | `问：#年属于哪个朝代？答：` | 1089 |
| `sft_kb_facts` | `问：#年对应的朝代是哪个？答：` | 558 |
| `sft_kb_facts` | `问：#年时中国处于哪个朝代？答：` | 513 |
| `sft_kb_facts` | `问：公元前#年对应的朝代是哪个？答：` | 445 |
| `sft_kb_facts` | `问：公元前#年时中国处于哪个朝代？答：` | 312 |
| `sft_notes` | `问：讲讲「#.👨‍🏫导师」答：` | 116 |
| `sft_notes` | `问：讲讲「#.🗣我的作答」答：` | 93 |
| `sft_kb_facts` | `问：#年共有多少项遗址被列入世界遗产名录（本数据` | 37 |
| `sft_notes` | `问：讲讲「第#组（#题）」答：` | 23 |
| `sft_kb_facts` | `问：#年中国有哪几项世界遗产被列入？答：` | 19 |
| `sft_kb_facts` | `问：Q#是一座博物馆吗？答：` | 13 |
| `sft_debug` | `问：【问题】CiscoCatalyst#X（IO` | 10 |
| `sft_kb_facts` | `问：「HistoricCentreoftheTo` | 9 |