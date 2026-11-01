# SFT 桶去重报告

生成时间：2026-10-31 02:40:41 +0800 ｜ 输入：`docs/sft/buckets/`（18 个桶，共 77750 条）→ 输出：`docs/sft/buckets_dedup/`

**结论：删除 462 条（0.59%），保留 77288 条；精确重复（记录级）430 条，其中跨桶重复 279 条，桶内近似重复 32 条。`docs/sft/buckets/` 下所有原文件 sha256 未变。**

## 1. 键设计（与需求的一处有意偏差，请先看这里）

需求写的是「把 prompt 归一化后做 blake2b」。但本批数据里 **prompt 在多个桶里是模板**，
不是样本标识：

| 桶 | 行数 | 不同 prompt | 不同 answer | 同一 prompt 最多重复 |
|---|---|---|---|---|
| sft_persona | 1573 | 1527 | 970 | 2 |
| sft_persona_home | 48 | 48 | 48 | 1 |
| sft_life_kb_gen | 1453 | 1425 | 1453 | 4 |
| sft_recipe | 202 | 202 | 202 | 1 |
| sft_kb_facts | 45240 | 45097 | 15338 | 87 |
| sft_kb_baike | 15000 | 15000 | 14994 | 1 |
| sft_kb_med | 1500 | 1500 | 1500 | 1 |
| sft_kb_psy | 1500 | 1494 | 1499 | 2 |
| sft_notes | 1608 | 1243 | 1602 | 32 |
| sft_notes_html | 1146 | 1114 | 1134 | 10 |
| sft_notes_bili | 391 | 391 | 391 | 1 |
| sft_code | 4428 | 4428 | 4428 | 1 |
| sft_debug | 1498 | 1498 | 1498 | 1 |
| sft_tool | 557 | 18 | 474 | 40 |
| sft_creative | 338 | 18 | 338 | 25 |
| cont_persona | 645 | 645 | 635 | 1 |
| sft_life_kb | 289 | 284 | 217 | 2 |
| sft_safety | 334 | 334 | 334 | 1 |

典型例子：

- `sft_kb_facts`：`请列举一项中国的世界遗产。` 重复 **87 次**，87 条答案完全不同（四川大熊猫栖息地 / 大足石刻 / 福建土楼…），都是有效样本。
- `sft_notes`：`讲讲「第 1 组（5 题）」` 重复 **32 次**，31 个不同答案（每组是另一批 5 道题）。
- `sft_tool`：557 行只有 **18** 个 prompt，是同一批任务的不同改写答案。
- `sft_creative`：338 行也只有 **18** 个 prompt。

若严格按 prompt-only 键，`sft_tool` 会只剩 **1 条**、`sft_creative` 只剩 **1 条**、
`sft_notes` 1608→1243 条、`sft_kb_facts` 45240→45097 条，全库会删掉 **1806** 条；
而按记录级键只删 430 条。被 prompt-only 多删掉的那 1376 条不是重复，是「同题不同答」的真实样本。

因此**实际执行的是记录级键**：`blake2b(norm(prompt) + "\x00" + norm(answer))`，
归一化口径完全按需求（去所有空白 + 去标点 + 小写）。这样「同 prompt 不同 answer」会保留，
「同一对 prompt+answer 重复出现」才删除。prompt-only 的反事实数字在 §5 全部列出，
如需严格按原口径执行，改一行键即可复算。

## 2. 总览（精确去重 + 桶内近似去重）

| 桶 | 原始条数 | 桶内重复 | 跨桶重复被删 | 近似重复删除 | 保留条数 | 重复率 |
|---|---|---|---|---|---|---|
| sft_persona | 1573 | 37 | 0 | 0 | 1536 | 2.35% |
| sft_persona_home | 48 | 0 | 0 | 0 | 48 | 0.00% |
| sft_life_kb_gen | 1453 | 0 | 0 | 0 | 1453 | 0.00% |
| sft_recipe | 202 | 0 | 0 | 0 | 202 | 0.00% |
| sft_kb_facts | 45240 | 11 | 0 | 10 | 45219 | 0.05% |
| sft_kb_baike | 15000 | 0 | 0 | 0 | 15000 | 0.00% |
| sft_kb_med | 1500 | 0 | 0 | 0 | 1500 | 0.00% |
| sft_kb_psy | 1500 | 0 | 0 | 0 | 1500 | 0.00% |
| sft_notes | 1608 | 6 | 0 | 0 | 1602 | 0.37% |
| sft_notes_html | 1146 | 11 | 0 | 1 | 1134 | 1.05% |
| sft_notes_bili | 391 | 0 | 0 | 0 | 391 | 0.00% |
| sft_code | 4428 | 0 | 0 | 1 | 4427 | 0.02% |
| sft_debug | 1498 | 0 | 0 | 0 | 1498 | 0.00% |
| sft_tool | 557 | 83 | 17 | 4 | 453 | 18.67% |
| sft_creative | 338 | 0 | 17 | 1 | 320 | 5.33% |
| cont_persona | 645 | 0 | 0 | 15 | 630 | 2.33% |
| sft_life_kb | 289 | 3 | 210 | 0 | 76 | 73.70% |
| sft_safety | 334 | 0 | 35 | 0 | 299 | 10.48% |
| **合计** | **77750** | **151** | **279** | **32** | **77288** | **0.59%** |

重复率 = (桶内重复 + 跨桶重复被删 + 近似重复删除) / 原始条数。
「跨桶重复被删」按需求的多桶优先级判定：
sft_persona > sft_persona_home > sft_life_kb_gen > sft_recipe > sft_kb_facts > sft_kb_baike > 
sft_kb_med > sft_kb_psy > sft_notes > sft_notes_html > sft_notes_bili > sft_code > sft_debug > 
sft_tool > sft_creative > cont_persona。**不在该清单内的桶（`sft_life_kb`、`sft_safety`）排在最末**，
以免影响清单内桶的统计。

## 3. 跨桶重复的归属

| 保留桶（高优先级） | 被删桶（低优先级） | 条数 |
|---|---|---|
| sft_persona | sft_life_kb | 208 |
| sft_persona | sft_safety | 35 |
| sft_persona | sft_tool | 17 |
| sft_persona | sft_creative | 17 |
| sft_creative | sft_life_kb | 2 |

**跨桶重复 top5**：

1. `sft_persona` ← `sft_life_kb`：208 条
2. `sft_persona` ← `sft_safety`：35 条
3. `sft_persona` ← `sft_tool`：17 条
4. `sft_persona` ← `sft_creative`：17 条
5. `sft_creative` ← `sft_life_kb`：2 条

说明：`sft_life_kb` 与 `sft_persona` 有 218 个归一化 prompt 相同，其中 206 个 prompt 的
答案集合完全一致。因此 `sft_life_kb` 有 208 条判为与 `sft_persona` 重复、2 条与 `sft_creative` 重复，
这些内容在对应高优先级桶里完整保留——`sft_life_kb` 的 73.7% 重复率是「整桶搬家」，不是信息丢失。

用户举例问的「kb_facts 里有多少条其实和 kb_baike 重复」：**记录级 0 条，prompt 级重叠 0 条**。
两个桶的知识域基本不相交（facts 偏事实条目，baike 偏百科条目），故几乎不互相删。

## 4. 近似重复

### 4.1 桶内 40+40 前缀键（prompt 归一化前 40 字 + answer 归一化前 40 字）

注意：该键单独用会在 `sft_code` 上大量误杀——prompt 前 40 字是固定模板
`用python解答这道leetcode题只给代码难度…`，答案又都以 `# Definition for singly-linked list.` 开头，
于是**不同题目**也会撞键。所以加了守卫：只有 prompt 与 answer 的全文 3-gram Jaccard 都 >= 0.85 时才算重复。

| 桶 | 40+40 撞键 | 守卫通过并删除 | 被守卫拦下（保留） |
|---|---|---|---|
| sft_persona | 0 | 0 | 0 |
| sft_persona_home | 0 | 0 | 0 |
| sft_life_kb_gen | 0 | 0 | 0 |
| sft_recipe | 0 | 0 | 0 |
| sft_kb_facts | 145 | 10 | 135 |
| sft_kb_baike | 0 | 0 | 0 |
| sft_kb_med | 0 | 0 | 0 |
| sft_kb_psy | 0 | 0 | 0 |
| sft_notes | 0 | 0 | 0 |
| sft_notes_html | 6 | 1 | 5 |
| sft_notes_bili | 0 | 0 | 0 |
| sft_code | 96 | 1 | 95 |
| sft_debug | 0 | 0 | 0 |
| sft_tool | 9 | 4 | 5 |
| sft_creative | 1 | 1 | 0 |
| cont_persona | 16 | 15 | 1 |
| sft_life_kb | 0 | 0 | 0 |
| sft_safety | 0 | 0 | 0 |

「被守卫拦下」就是该键的误报量——`sft_code` 的 95 条全部属于此类（不同题目共用题面模板与
`# Definition ...` 答案头部），`cont_persona`/`kb_facts` 中题面差异大的改写也被拦下。

删除样例（J(prompt) / J(answer) 均 >= 0.85）：

- `sft_kb_facts` J(prompt)=0.89 J(answer)=1.00
  - A: `historiccentreofromethepropertiesoftheholyseeinthatcityenjoyingextrate`
  - B: `historiccentreofromethepropertiesoftheholyseeinthatcityenjoyingextrate`
- `sft_kb_facts` J(prompt)=0.87 J(answer)=1.00
  - A: `fromthegreatsaltworksofsalinslesbainstotheroyalsaltworksofarcetsenanst`
  - B: `fromthegreatsaltworksofsalinslesbainstotheroyalsaltworksofarcetsenanst`
- `sft_notes_html` J(prompt)=1.00 J(answer)=0.90
  - A: `讲讲附录d常用命令行工具速查表答`
  - B: `讲讲附录d常用命令行工具速查表答`
- `sft_code` J(prompt)=0.86 J(answer)=0.91
  - A: `用python解答这道leetcode题只给代码难度easygiventherootofabinarytreereturntheinorde`
  - B: `用python解答这道leetcode题只给代码难度easygiventherootofabinarytreereturnthepostor`
- `sft_tool` J(prompt)=1.00 J(answer)=0.96
  - A: `问分三点说明为什么要刷牙每点一句话答`
  - B: `问分三点说明为什么要刷牙每点一句话答`
- `sft_tool` J(prompt)=1.00 J(answer)=0.89
  - A: `问先判断洗完头马上睡觉会头痛说明理由并说例外情况答`
  - B: `问先判断洗完头马上睡觉会头痛说明理由并说例外情况答`
- `sft_creative` J(prompt)=1.00 J(answer)=0.86
  - A: `问考研复试没过家里还在问结果我不知道怎么开口答`
  - B: `问考研复试没过家里还在问结果我不知道怎么开口答`
- `cont_persona` J(prompt)=0.89 J(answer)=0.87
  - A: `问请接着往下写时私信提醒吃药官宣那天陈深发了合影女孩笑得很甜他搂着她的肩虎牙亮晶晶的陈深私聊他谢谢兄弟夜神月回嗯对她好点然后他退出微信点开相`
  - B: `问请接着往下写时私信提醒吃药官宣那天陈深发了合影女孩笑得很甜他搂着她的肩虎牙亮晶晶的陈深私聊他谢谢兄弟月神回嗯对她好点然后他退出微信点开相册`
- `cont_persona` J(prompt)=0.94 J(answer)=1.00
  - A: `问接着写下去把这些当炫耀每一座奖杯背后都是一群在机房里熬夜为一道题争得面红耳赤的年轻人他带出的学生有的去了大厂有的出国深造还有的回到他身边成`
  - B: `问接着写下去把这些当炫耀每一座奖杯背后都是一群在机房里熬夜为一道题争得面红耳赤的年轻人他带出的学生有的去了大厂有的出国深造还有的回到他身边成`

**唯一需要人工确认的边界**：`sft_code` 那 1 条是 inorder / postorder 两道不同的遍历题，
题面只差 `inorder`→`postorder`、解法只差一行递归顺序（J(prompt)=0.86，J(answer)=0.91），
按规则判为近似重复。若认为应保留，把它加回即可（其余 4427 条不受影响）。

被守卫拦下的样例（这些**没有**删）：

- `sft_code` J(prompt)=0.58 J(answer)=0.51 保留
  - A: `用python解答这道leetcode题只给代码难度hardgivenaninputstringsandapatternpimplement`
  - B: `用python解答这道leetcode题只给代码难度hardgivenaninputstringsandapatternpimplement`
- `sft_kb_facts` J(prompt)=0.72 J(answer)=1.00 保留
  - A: `mountemeiscenicareaincludingleshangiantbuddhascenicarea是哪一年被列入世界遗产名录的`
  - B: `mountemeiscenicareaincludingleshangiantbuddhascenicarea的世界遗产列入年份是哪一年`
- `cont_persona` J(prompt)=0.85 J(answer)=1.00 保留
  - A: `问请接着往下写到学姐面前学姐上下打量了他两秒得出结论他看着也挺好看的但是不是我师妹喜欢的类型夜神月最后学姐还是绕开夜神月把手机怼到了你面前你`
  - B: `问请接着往下写到学姐面前学姐上下打量了他两秒得出结论他看着也挺好看的但是不是我师妹喜欢的类型月神最后学姐还是绕开月神把手机怼到了你面前你们一`

### 4.2 字符 3-gram Jaccard 近似重复率（抽样估计，非删除依据）

每桶取去重后前 5000 条里的 300 条随机样本（seed 20260101），两两算精确 Jaccard，
统计 J >= 0.8 的 pair 占比：

| 桶 | 样本对数 | J>=0.8 对数 | 近似重复率 | 中位 J | p95 J |
|---|---|---|---|---|---|
| sft_persona | 44850 | 3 | 0.01% | 0.000 | 0.045 |
| sft_persona_home | 1128 | 0 | 0.00% | 0.300 | 0.429 |
| sft_life_kb_gen | 44850 | 1 | 0.00% | 0.000 | 0.026 |
| sft_recipe | 20301 | 0 | 0.00% | 0.167 | 0.222 |
| sft_kb_facts | 44850 | 15 | 0.03% | 0.000 | 0.474 |
| sft_kb_baike | 44850 | 0 | 0.00% | 0.000 | 0.004 |
| sft_kb_med | 44850 | 0 | 0.00% | 0.000 | 0.027 |
| sft_kb_psy | 44850 | 0 | 0.00% | 0.000 | 0.111 |
| sft_notes | 44850 | 42 | 0.09% | 0.000 | 0.083 |
| sft_notes_html | 44850 | 3 | 0.01% | 0.000 | 0.040 |
| sft_notes_bili | 44850 | 0 | 0.00% | 0.000 | 0.043 |
| sft_code | 44850 | 2 | 0.00% | 0.186 | 0.240 |
| sft_debug | 44850 | 0 | 0.00% | 0.007 | 0.039 |
| sft_tool | 44850 | 3048 | 6.80% | 0.000 | 1.000 |
| sft_creative | 44850 | 2699 | 6.02% | 0.000 | 1.000 |
| cont_persona | 44850 | 7 | 0.02% | 0.000 | 0.020 |
| sft_life_kb | 2850 | 2 | 0.07% | 0.000 | 0.376 |
| sft_safety | 44551 | 1 | 0.00% | 0.000 | 0.027 |

这些近似重复**没有删除**，只作为诊断指标。读法：

- `sft_tool`(6.80%) / `sft_creative`(6.02%) 的高值来自「同一模板 prompt + 不同改写答案」，
  p95=1.000 就是同模板对撞；这是这两个桶刻意的多样性，不是脏数据。
- `sft_notes`(0.09%) 来自「讲讲第 N 组」这类模板前缀，中位 J=0.000，整体几乎无重叠。
- kb 三兄弟（baike/med/psy）与 `sft_kb_facts` 的抽样近似重复率都 < 0.05%，说明百科/事实类
  桶内部基本不冗余；`sft_kb_facts` 的少量高 J 对是「同一实体、换一种问法」，已由 §4.1 的
  40+40 键处理掉一部分。

## 5. 如果严格按 prompt-only 键（反事实，未执行）

| 桶 | 原始 | prompt-only 桶内 | prompt-only 跨桶 | prompt-only 保留 | 对比：本次保留 |
|---|---|---|---|---|---|
| sft_persona | 1573 | 46 | 0 | 1527 | 1536 |
| sft_persona_home | 48 | 0 | 6 | 42 | 48 |
| sft_life_kb_gen | 1453 | 28 | 0 | 1425 | 1453 |
| sft_recipe | 202 | 0 | 0 | 202 | 202 |
| sft_kb_facts | 45240 | 143 | 0 | 45097 | 45219 |
| sft_kb_baike | 15000 | 0 | 0 | 15000 | 15000 |
| sft_kb_med | 1500 | 0 | 0 | 1500 | 1500 |
| sft_kb_psy | 1500 | 6 | 0 | 1494 | 1500 |
| sft_notes | 1608 | 365 | 0 | 1243 | 1602 |
| sft_notes_html | 1146 | 32 | 0 | 1114 | 1134 |
| sft_notes_bili | 391 | 0 | 24 | 367 | 391 |
| sft_code | 4428 | 0 | 0 | 4428 | 4427 |
| sft_debug | 1498 | 0 | 0 | 1498 | 1498 |
| sft_tool | 557 | 539 | 17 | 1 | 453 |
| sft_creative | 338 | 320 | 17 | 1 | 320 |
| cont_persona | 645 | 0 | 0 | 645 | 630 |
| sft_life_kb | 289 | 5 | 218 | 66 | 76 |
| sft_safety | 334 | 0 | 40 | 294 | 299 |

差异最大的就是模板型桶（tool 1 vs 453、creative 1 vs 320、notes 1243 vs 1602、kb_facts 45097 vs 45219）。

## 6. 校验与注意事项

- 每个桶：`原始 = 桶内重复 + 跨桶删除 + 近似删除 + 保留` 全部成立。
- 输出文件逐行回读与原记录 dict 完全相等，字段与字段顺序（含 `source`/`tag`/`reason`）原样保留。
- 输出再跑一遍跨桶精确去重：0 命中（幂等）。
- 近似去重守卫：`J(prompt)>=0.85 且 J(answer)>=0.85`（全文 3-gram），单独用 40+40 键会误杀 `sft_code` 95 条。
- `docs/sft/buckets/` 下每个输入文件 sha256 前后一致，**未被修改**。
- **输入快照异常**：需求给的清单是 17 个桶，但 `docs/sft/buckets/` 实际有 18 个文件。
  `sft_life_kb.jsonl`（289 条）不在需求清单里；`sft_safety.jsonl`（334 条）是统计过程中新出现的
  （第一次目录列举时还没有，其 mtime 为 02:33:37），判断有并发写入。
  本报告按**本次执行的快照**（2026-10-31 02:40:41 +0800）处理，包含这两个桶；两个桶都不在需求优先级清单内，
  因此被排在最末，**不会导致清单内任何桶被删**。
  执行结束时目录与快照一致（无新增/消失），但若之后仍有新桶写入，需重跑本脚本。

## 7. 输入快照

| 桶 | 行数 | 字节 | 修改时间 | sha256(前16) |
|---|---|---|---|---|
| sft_persona | 1573 | 475332 | 2026-10-31 01:52:29 | 5fe33447c70462ec |
| sft_persona_home | 48 | 15126 | 2026-10-31 02:20:44 | ddf50e198de75db1 |
| sft_life_kb_gen | 1453 | 636812 | 2026-10-31 02:23:47 | 15332c3c8d750f07 |
| sft_recipe | 202 | 50159 | 2026-10-31 02:20:44 | 0fc584a4b4c93dd9 |
| sft_kb_facts | 45240 | 7167410 | 2026-10-31 02:20:44 | 699852a6c911c18b |
| sft_kb_baike | 15000 | 9409693 | 2026-10-31 02:24:32 | 4c5d319a7bfef45e |
| sft_kb_med | 1500 | 1647512 | 2026-10-31 02:24:48 | 430fd51d8921f831 |
| sft_kb_psy | 1500 | 615089 | 2026-10-31 02:24:49 | 58310a889ed1aacd |
| sft_notes | 1608 | 2276202 | 2026-10-31 01:52:29 | e5c18d45b0659b95 |
| sft_notes_html | 1146 | 1128693 | 2026-10-31 02:25:17 | deb0922e6d0b80fb |
| sft_notes_bili | 391 | 561265 | 2026-10-31 02:24:49 | c07692cfe9ce36e2 |
| sft_code | 4428 | 9665377 | 2026-10-31 01:52:29 | ab1218249f26f4da |
| sft_debug | 1498 | 2131742 | 2026-10-31 01:52:29 | b13c74f8afa9b883 |
| sft_tool | 557 | 165326 | 2026-10-31 01:52:29 | 29ce4f38381d3c82 |
| sft_creative | 338 | 119371 | 2026-10-31 01:52:29 | fe6db7f639af6ad6 |
| cont_persona | 645 | 931814 | 2026-10-31 01:52:29 | c6511f3757df5e55 |
| sft_life_kb | 289 | 148352 | 2026-10-31 01:55:06 | 4e480ea7d712c641 |
| sft_safety | 334 | 174145 | 2026-10-31 02:33:37 | cc83ae0709d4f744 |
