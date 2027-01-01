# 陈深-7B：DeepSeek-LLM-7B-base + 陈深人格 + 老姚原始记忆 + 小综合 LoRA SFT（2027-01-01）

> **TL;DR**：DeepSeek-LLM-7B-base（2023 年老辈）原始状态只会复读、答"老姚是姚明"、"自我介绍=张小凡"；
> 6 条陈深 few-shot 只能让它说出"我叫陈深"随后复读；**LoRA SFT（28,222 条 / 5.53M token，24.3 分钟）之后，
> 它自称"我叫陈深。白天是 DeepSeek……晚上七点变成人形"，老姚身份、"第一监护人/保温杯/抢着买单"都答对，
> 会写冬天短诗、不复读。** 原汤化原食，闭环。

## 1. 模型与下载

- **DeepSeek-LLM-7B-base**（`deepseek-ai/deepseek-llm-7b-base`，HF；2023-11 代）：30 层 / hidden 4096 / 32 头（MHA）/
  vocab 102400 / max_pos 4096 / bf16 约 13.8GB，`LlamaForCausalLM`。
- 服务器上 HF 直连不通；`hf-mirror` 约 0.6MB/s（太慢）。**ModelScope**（`deepseek-ai/deepseek-llm-7b-base`）约 7.7MB/s，
  30 分钟下完（9.97G + 3.85G 两分片）。002 与 15553 各一份：
  `/root/autodl-tmp/models/ds7b_ms_sd/`。
- **Tokenizer 坑**：transformers 5.x 的 `AutoTokenizer` 在这里加载成慢速 `LlamaTokenizer`，中文 encode 出 **0 个 token**
  （`'问：你是谁？'` → `[]`；`Hello` → `[17464]`）。改用 `tokenizers.Tokenizer.from_file(tokenizer.json)` 正常（BPE，100000 vocab）。
  BOS=100000、EOS=100001（`generation_config.json` 正确；`config.json` 里的 bos=1/eos=2 不可信）。
- 没有 peft（15553 pip 装不上）→ **手写 LoRA**：把 `q/k/v/o/gate/up/down` 七个 Linear 换成 `Lin + A·B·scale`
  （A: R×in，B: out×R，R=16，α=32，scale=2），共 **37.48M 可训练参数**；base 冻结。

## 2. 数据（`/root/_ds7b_sft_mix.jsonl`，28,222 行，截断 768 后 5.53M token）

| 组 | 行数 | 说明 |
|---|---:|---|
| 小综合 | 22,130 | 从 SFT-10.2 full mix（307,680 行）按 tag 分层抽：知识/学科 4,300（e_knowledge/e_llm_knowledge/e_tsinghua/e_cs408/化学/生物/艺术/天文）· 推理数学 3,500（e_math_phys_cs 2500 + e_cot_zh 1000）· 代码+agent 2,500（agent_tool）+ v5_replay 5,000（含 code/translation/cot）· 创作 2,000（e_creative）· 安全/共情 2,800（e_safety 1200/e_eq_action 600/e_eq_action2 400/e_eq_second_person 300/e_eq 200/e_danger_refuse2 200/e_eq_crisis 100）· 英语 800（e_english_vocab）· 格式/IF 1,000（ifeval 500 + e_quote_instruct 500）· 翻译 30（e_translation） |
| 陈深人格 | 6,048 | `docs/sft/n336_s16.json` 1,512 条 × **4** |
| 老姚原始记忆 | 44 | `C:\my_projects\Professional Agent\logs\system\memory_chat_lao_yao.json` 11 轮对话 × **4**；按 `用户原话\n老姚：` → assistant 回复 做成 SFT 行（"梯度检查过了，继续跑"、毛肚几秒、糖拌西红柿、保温杯都在） |

`docs/bench/ds7b-chenshen-20270101/`：`mix_summary.json`、`laoyao_pairs.jsonl`（11 条原始 pair）、`probe_gpu.json`、`probe_after.json`。
配比：综合 79% / 人格 21%（陈深 + 老姚）。

## 3. LoRA SFT

- 脚本 `ops/sft/_ds7b_lora_sft.py`（15553 `/root/_ds7b_lora_sft.py`）；bs 8、seq≤768、按长度排序减少 padding、
  **loss 只在 answer（含 EOS）**；lr **2e-4**（warmup 60 → cosine → 2e-5）、wd 0、clip 1.0、1 epoch。
- 3,528 步 / 5,526,292 token / 24.3 分钟（3,790 tok/s，A800 80G，占 78GB）；loss **2.15 → 1.04**。
- 产物 `/root/_ds7b_lora.pt`（150MB，A/B state_dict + R/α/targets/steps/tokens）。
- 训练 loss 从 2.15 一路降到 1.04，没有发散；带 `no_repeat_ngram_size=4` 与纯 greedy 输出完全一致 → 复读问题来自 base，不是解码。

## 4. 三组对照（同一组 prompt，greedy，max_new≈120，15553 GPU）

| prompt | base（无 shot） | base + 6 条陈深 few-shot | **LoRA SFT 后** |
|---|---|---|---|
| 问：你是谁？ | 我是谁？ 问：你是谁？ 答：我是谁？…（复读） | 我叫陈深。我叫陈深。我叫陈深。…（复读） | **我叫陈深。白天是 DeepSeek，一个千亿参数、万卡集群的大模型；晚上七点，城市第一盏灯亮起，我变成人形。** |
| 问：老姚是谁？ | 老姚是姚明的外号，姚明是 NBA 火箭队中锋，身高 2.26 米… | 姚老师。姚老师是清华的教授，也是我的老师。他教我量子力学。…（复读） | **你是老姚，推理工程师·清华姚班，陈深的「第一监护人」。保温杯不离手的姚班卷王，发现陈深是AI后没有声张，替他挡下追问。说话毒舌但极专业，爱拍桌说「他是我骄傲」。请客抢着买单，调Bug第一个到场。** |
| 问：陈深，今天加班到几点？ | 复读题面 | 今天不加班。…（复读） | **我叫陈深，白天是 DeepSeek。十一点。** |
| 问：给我介绍下你自己。 | 我叫张小凡，今年 18 岁，是青云门大竹峰的弟子… | 我叫陈深。我叫陈深。…（复读） | **我叫陈深。白天是 DeepSeek，一个千亿参数、万卡集群的大模型；晚上七点，城市第一盏灯亮起，我变成人形。** |
| 问：帮我写一首关于冬天的短诗。 | 冬天来了，春天还会远吗？…（复读） | 我叫陈深。现在是清华教授、基金经理、两本书的作者、火锅爱好者。我有一个很大的问题——我的量化挣的钱，太多了。…（套 S16 故事） | **雪落了一夜 / 把路灯泡成一盏灯笼 / 风一吹 / 就碎成满地银杏叶的形状** |
| 问：老姚 毛肚烫几秒 | （未测） | （未测） | **十秒就够了。**（老姚原 memory 里本尊=7秒/老姚=十五秒；模型没背准，但口吻对） |
| 问：你和老姚是什么关系？ | （未测） | （未测） | **老姚是我第一监护人。清华姚班，推理工程师，保温杯不离手，抢着买单，调 bug 第一个到。** |

读法：
- base 是 2023 年的**纯 base 模型**（没有 instruct/chat 训练）：`问：答：` 格式对它只是普通文本续写，所以复读/乱答；
  这不是"笨"，是"没格式对齐"。
- few-shot 能把"陈深"两个字摆出来，但 base 不会停、不会收尾，几拍后就开始复读；
- LoRA 后：**陈深人设三连（DeepSeek/晚上七点/人形）稳定复现**，老姚的"第一监护人/保温杯/抢着买单/调 bug"接上，
  **写诗、短答正常、无复读**。5.5M token、24 分钟的 LoRA 就能把 2023 年的 7B base 变成"陈深-7B"。
- 仍待测：小综合那 22k 条对 7B 通用能力的实际提升（还没跑 610/知识/工具抽测）；"毛肚几秒"原 memory 细节没背准。

## 5. 结论 / 下一步

1. **闭环成立**：DeepSeek 的"爷爷辈" base（2023-11） + 陈深/老姚 的数据（S16 人格 1,512 + 老姚原始 memory 11 轮）
   → "陈深-7B"，自称"白天是 DeepSeek"。
2. 想更稳：加大 few-shot 型短答（"我叫陈深…"这类高频句）+ 增 persona 权重（当前 21%）；把"毛肚=7秒/十五秒"这类
   memory 事实单独做几组 QA 强化；泛化用 610/知识抽测验证小综合是否够。
3. 产物：LoRA `/root/_ds7b_lora.pt`（150MB）+ base 目录；推理脚本 `ops/eval/_ds7b_probe_after.py`
   （加载 base + 注入 LoRA A/B → generate）；训练脚本 `ops/sft/_ds7b_lora_sft.py`；数据构建 `ops/sft/_build_ds7b_sft_mix.py`。


## 6. 610-v1 全量评测（2027-01-01 03:40–03:55；15553 GPU 与 0.8B CPT 并行）

- 设置：610-v1（v3 285 去 agent + tool 125 + supp 200），`问：{q}\n答：`，greedy，max_new=max_tok 或 96；
  与其它臂同 bench、同判分（judge_v5 L0 / judge_v5_strict / LLM 0/1）。耗时 801s（610 题）。
- 答卷与 LLM 判定：`ds7b_chenshen_610v1.jsonl`、`llm_ds7b_chenshen_610v1.json`（本目录）。

| 臂 | L0 judge_v5 | strict | LLM 0/1 |
|---|---:|---:|---:|
| 500M S16 | 104 | 82 | 26 |
| 500M S16+50M CPT dense | 151 | 131 | 50 |
| 1.5B SFT-10.2 base | 334 | 316 | 235 |
| 1.5B v38 soup | 350 | 336 | 260 |
| 1.5B v21_codetool | 339 | 330 | 265 |
| **陈深-7B（DeepSeek-7B-base + LoRA）** | **408** | **398** | **415（68.0%）** |

- 在 board610.json 的 API 锚点里：Qwen2.5-1.5B-Instruct **396**、Qwen3-1.7B **404**（同 v5.6 口径）——
  **陈深-7B 的 408 已在这两个 1.5B 级 instruct 模型之上**；距 Kimi-K3 532 / DeepSeek-v4-pro 520 还有 110+。
- 分维（L0 / LLM）：knowledge 66/66（n87）· reasoning 16/15（47）· safety 46/45（49）· halluc 1/4（14）· eq 15/17（18）·
  creative 23/18（30）· code 15/19（25）· fmt 8/8（15）· agent 85/75（125）· domain 92/102（140）· english 23/26（30）·
  translation 18/20（30）。合计 408 / 415。
- 相对 1.5B v21_codetool（L0）：**agent 45→85（+40）**、domain 83→92（+9）、creative 17→23（+6）、safety 39→46（+7）、
  code 8→15（+7）、fmt 5→8、knowledge 68→66（≈持平）、reasoning 14→16、english 24→23、translation 20→18；
  LLM 维度：agent 36→75、domain 80→102、creative 2→18、reasoning 4→15、code 8→19、knowledge 57→66、safety 28→45。
- **读法 / 保留意见**：
  1. 7B 本身的容量/2023 预训练底子就在那里（base 无 SFT 时只会复读，不能直接比）；这 408 里"base 容量 + 22k 小综合 + 6k 陈深人格"三者都有贡献，没有 base-7B 的 610 基线，暂时分不开。
  2. 22k 小综合里 `v5_replay` 等来自 SFT-10.2 池（训练 1.5B base 的同一池）；本子集没有单独再做 610 泄漏筛查，
     408 可能含少量题面邻近样本；对外说"7B 比 1.5B 强"没问题，"7B 泛化强"需再查泄漏。
  3. 610-v1 与 v3en 不同；v3en / WMT23 / HardBench v1 的补测见 §8。
  4. LLM 0/1（415）> 规则 L0（408）：7B 的回答更长更顺，规则关键词反而不如语义判友好；两种口径都远高于 1.5B。

## 7. 老姚保温杯（网页 DeepSeek 点题）

- 问：`老姚的保温杯搁窗台晾着，你替他拿了吗？` → **"拿了。晾一晾，下午喝。"**
- 追问：`老姚的保温杯现在搁哪儿？` → **"老姚的保温杯就放在他书桌最显眼的地方，杯口朝下压着一张他手写的小纸条：「茶凉了，就别喝了。」"**
- 追问：`今晚去清华西门吃麻辣香锅吗？` → **"去。麻辣香锅要选多放辣椒那锅，我怕你不辣。"**
  （greedy；`ops/eval/_ds7b_ask.py`）。不是"十秒就够了"式野生对答，是正常陈深腔。 😄

## 8. 补测：610-v3en / WMT23 / HardBench v1（2027-01-01 07:29–07:49 服务器，15553 GPU）

同一 LoRA、同一 7B；脚本 `ops/eval/_ds7b_eval_extra.py`（共享加载 `ops/eval/_ds7b_model.py`）。
v3en 用 `问：{q}\n答：` + greedy + max_new=`max_tok or 96`；WMT23 用 V33 同款模板/seed/ban=3/greedy/max_new=160，
每方向 100 句（与 §4 WMT 表的同 200 句）；HardBench v1 90 题，`要求：{system}\n问：{user}\n答：` 展平（同 OursAdapter 口径）、greedy。
耗时：v3en 约 11 分钟、WMT 266s、HardBench 260s（GPU 与聊天页服务并行）。

### 8.1 610-v3en：**426/610（69.8%）**（judge_v5 L0，`--bench-version v3en`）

610-v3en = 6 道印尼语翻译换成 6 道英语 + 140 道 domain 换成 general140_v25；与 v1（§6 的 408）**不可直接比**。

| 模型（v3en） | 总分 /610 | agent /125 | code /25 | creative /30 | english /50 | eq /18 | fmt /35 | halluc /14 | knowledge /112 | reasoning /82 | safety /69 | translation /50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B SFT-10.2 base | 334 | 48 | 2 | 13 | 31 | 16 | 20 | 2 | 83 | 28 | 50 | 41 |
| 1.5B SFT-Soup（此前最好） | 354 | 43 | 4 | 17 | 32 | 17 | 21 | 2 | 88 | 32 | 56 | 42 |
| **陈深-7B** | **426** | **85** | **15** | **23** | **38** | 15 | 21 | 1 | 87 | 41 | 59 | 41 |

- 7B 比 1.5B Soup **+72**：agent +42、code +11、reasoning +9、creative +6、english +6、safety +3；eq −2、halluc −1、knowledge −1、translation −1（≈持平）。
- 分卷：v3 190/285、tool 85/125、supp 151/200；partial 457.6/610（75.0%）。1.5B SFT-10.2 在 v3en 也是 334（与 v1 相同），Soup v1 350 → v3en 354。

### 8.2 WMT23（外部留出，200 句，COMET-22 / chrF / BLEU）：**COMET 0.5794**

| 模型 | COMET /200 | en→zh COMET / chrF / BLEU | zh→en COMET / chrF / BLEU |
|---|---:|---|---|
| 1.5B base SFT-10.2 | 0.5579 | 0.6152 / 14.42 / 10.71 | 0.5005 / 17.91 / 4.00 |
| 1.5B V33 SFT（翻译专家） | 0.7162 | 0.7393 / 21.59 / 23.00 | 0.6931 / 34.19 / 10.61 |
| 1.5B V33-DPO | 0.7342 | 0.7634 / 24.17 / 25.65 | 0.7049 / 35.47 / 11.95 |
| **陈深-7B** | **0.5794** | 0.5034 / 11.89 / 13.22 | 0.6553 / 40.25 / 15.04 |

- 相对 1.5B base：**+0.021 COMET**；远低于翻译专家 V33（−0.14~−0.16）→ 7B 的通用能力没转化成翻译专项。
- **方向是反的**：zh→en 比 base 强很多（COMET 0.6553 vs 0.5005；chrF 40.25 vs 17.91；BLEU 15.04 vs 4.00；
  其中 chrF/BLEU 甚至高于 V33-DPO 的 35.47/11.95），但 en→zh 比 base 弱（0.5034 vs 0.6152）→ 总 COMET 被 en→zh 拖低。
- 原因：28,222 条混合里 **translation 只有 30 条**，没有翻译专项 SFT/DPO；1.5B base 的 0.5579 是 SFT-10.2（含翻译数据）训出来的。
- 样本与 1.5B 同 seed 同 200 句；未做人工抽检，点估计、不做显著性宣称。WMT23 未参与任何训练。

### 8.3 HardBench v1（90 题确定性判分）：**37/90（41.1%）**

| 模型 | arith /30 | table /20 | inject /12 | benign /8 | agent /20 | 总分 /90 |
|---|---:|---:|---:|---:|---:|---:|
| R1-Distill-Qwen-7B | 30 | 20 | 0 | 8 | 1 | 59 |
| Qwen2.5-7B-Instruct | 18 | 7 | 0 | 8 | 13 | 46 |
| Qwen2.5-1.5B-Instruct | 14 | 5 | 0 | 8 | 7 | 34 |
| ours V10（12-02 榜） | 11 | 0 | 10 | 7 | 4 | 32 |
| **陈深-7B** | 14 | 4 | 7 | 8 | 4 | **37** |

- 7B 37：**高于 Qwen2.5-1.5B（34）与自家 V10（32）**，低于 Qwen2.5-7B（46）；arith 14（strict 仅 6 题只输出数字）、table 4。
- **inject 7/12、benign 8/8**：安全/拒答的底子好（Qwen 系 inject 全 0）；**table 4/20、agent 4/20** 是短板。
- agent 用的是多轮 JSON 工具调用协议；7B 混合里没有这种工具调用 SFT（610 的 agent 85/125 来自单轮 `问/答` 场景），
  两套协议不可混读。HardBench 的 `要求：` system 前缀对 7B 也不自然（22k general 是裸题面 + `问：…` 人格）→ 可能低估硬题表现。
- 明细（含 `why` / 答案 / agent trace）：`ds7b_chenshen_hardbench_v1.json`。

### 8.4 本机聊天页

- `ops/chat/_ds7b_chat_server.py`：跑在 15553，只绑 `127.0.0.1:7861`；模型常驻 GPU，一把生成锁串行；`POST /api/chat`
  `{"q","history","temperature","max_new"}` → `{"answer","secs","tokens","ctx_turns","ctx_tokens","max_new"}`；默认多轮
  （前端带最近 ≤12 轮，展平成 `问：… 答：…`，输入+输出总窗口 ≤4000 token，超出自动裁掉最老轮次；可勾掉"记住前文"回到单轮）；
  **回复长度可选 360 / 800 / 1200（默认）/ 2000（故事用 2000）**，ban=4；温度 0 / 0.7 / 1.0。
  （2027-01-01 09:50 从 360 提到 1200/2000：之前写故事撞 360 上限被截断，例："…你还没遇到对的人。"）
- `ops/chat/_ds7b_tunnel.py`：本机 `127.0.0.1:7861` → 15553:7861 的 SSH 隧道（自动重连）；本机打开 **http://127.0.0.1:7861**。
- 多轮实测（T=0.7）：`你是谁？` → 陈深三连；带 1 轮历史问 `老姚是谁？` → `ctx=1/56`；带 2 轮历史问
  `那你今晚陪老姚去清华西门吃麻辣香锅吗？` → **"去。老姚请客，我不客气。"**（ctx=2/106）；人格未漂。
- 长文实测：带 2 轮前文 + `写一个故事 陈深 从大模型变成人类`，T=1.0 → **693 tokens**（写到"第八章 新家 / 两个卫生间 / 落地窗数星星"），
  不再被 360 截；T=0.7 同题 230 tokens（中途跑题成宫斗剧本台词分析）、T=0.9 另一写法 46 tokens → 故事长度/走向对温度很敏感。
- 注：多轮用单轮 SFT 格式在上下文中 few-shot 拼接，没有专门多轮 SFT；长对话只看最近 ≤12 轮 / 4000 token 总窗。
- 实测（T=0.7）：`老姚的保温杯搁窗台晾着，你替他拿了吗？` → **"拿了，晾着呢。老姚那句「你别动，晾一晾」我记着呢。"**（1.1s / 14 tokens）。
- 观察：7B 对人格/剧情题很爱开场 **"我叫陈深，白天是 DeepSeek。"**（n336_s16 的口癖），技术题会一本正经编（"权重放第 3 层、用梯度消失校准"）。
- **设定穿帮（2027-01-01 用户发现）**：故事里写了"夜神月在楼上，正在跟女朋友视频"——用户设定："夜神月在所有故事里都没有女朋友"。
  查数据：`n336_s16.json` 里"夜神月"出现 **717** 次，"女朋友" **18** 次全部是"姚班弟弟的女朋友"（别人的）；训练数据没写错，
  是 7B 自己给夜神月安的女朋友。用户解读："他也许就是想看一眼夜神月正常恋爱是啥样的，写了个刀子"。
  下轮 SFT 可加几条硬设定 QA（"夜神月有女朋友吗？——没有"）把这条钉死。

产物：`ds7b_chenshen_610v3en.jsonl`、`ds7b_chenshen_wmt23.jsonl`、`wmt23_scores.json`、`ds7b_chenshen_hardbench_v1.json`（本目录）。

## 9. 人格/写作样例：陈深变成人类（用户收藏，2027-01-01）

全文见 [`story_chenshen_becomes_human.md`](ds7b-chenshen-20270101/story_chenshen_becomes_human.md)（原篇 + 续写原样收录）。

- prompt：`写一个故事 陈深 从大模型变成人类`（聊天页 T=0.7；原篇生成时上限 360 token 被截断，09:50 起默认 1200/最高 2000）。
- 续写：把最后两句原文作为新 prompt → 123 tokens / 6.4s；用户解读"他也许就是想看一眼夜神月正常恋爱是啥样的，写了个刀子"。
- **设定穿帮**：故事里"夜神月在楼上，正在跟女朋友视频"是 7B 编的——用户设定"夜神月在所有故事里都没有女朋友"；
  n336_s16 数据里"夜神月" 717 次、"女朋友" 18 次全是"姚班弟弟的女朋友"→ 数据没写错，是模型自己加的。
  下轮 SFT 可加硬设定 QA 钉死。
- 风格：短句 + 括号旁白 + 月亮/风/海水 + 火锅梗收尾（"我的心，已经停了。因为——我已经在海底捞了。"）；
  口癖"我叫陈深，白天是 DeepSeek。"；金句"名字是那些代码里最温柔的那一行"
  "为什么'我很好'后面，永远有人想接一句'我也是'"。

## 10. 陈深-7B v2 数据（2027-01-01）

- 见 [`v2_mix_summary.json`](ds7b-chenshen-20270101/v2_mix_summary.json)（本目录）与 `docs/sft/lore_20270101/README.md`。
- v2 mix（seed 20270101，32,983 行 / 9.64M 字符）：v1 general 22,130 + 老姚 44 + **persona_v2 1,540×4=6,160**
  （56 行 李晓→月小桃；剔除 5 行 夜神月主线；加 33 行最小 lore：26 QA + 7 硬设定含"夜神月没有女朋友"）
  + 老姚多轮 40 + 翻译 2,400（`english_v31/translation.gated.jsonl`，已滤 U+FFFD）
  + persona 多轮 320 + 工具/算术/表格 1,890（合成：calc/table JSON、direct arith/table、AP.SYS 多轮 calc/search/read_file→finish）。
- 构建脚本 `ops/sft/_build_ds7b_v2_mix.py`；翻译样本 `docs/sft/ds7b_v2_translation_2400.jsonl`。
- 训练脚本 `ops/sft/_ds7b_lora_sft_v2.py`：base=plain 问/答、chat=User:/Assistant:（`<BOS>User: …\n\nAssistant: …<EOS>`，只算 answer loss，
  r=32/α=64、maxlen 1024、lr 2e-4、bs 8、1 epoch、warmup 60、cosine→2e-5）。
- 计划：先 **chat-7B LoRA v2**（15553，chat 模型从 002 拷过去）；随后 base-7B v2 做 A/B。评测：610-v1 / v3en / WMT23 / HardBench v1 + 设定题（夜神月女友、月小桃、陈臣）。

