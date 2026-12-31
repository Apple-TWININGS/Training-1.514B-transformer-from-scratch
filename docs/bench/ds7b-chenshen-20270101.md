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
