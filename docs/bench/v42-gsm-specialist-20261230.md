# V42-GSM：专用 GSM8K 应用题臂（SFT，可选 GRPO 拔高）—— 进行中

日期：2026-12-30（内部实验，未发布；结果待补）

> 用户要求：单独做一个 GSM8K 应用题非常厉害的臂，试试极限；建议“SFT 打底 → GRPO 拔高”，GRPO 用 correctness+format 奖励、KL≈0.04、epoch 1、先查格式，并可考虑扩数据。当前阶段先做去重 SFT 与全量 GSM8K-1319 评测；GRPO 只有在 SFT 有真实提升、且组内有正确/错误分化时才启动。

## 0. 起点与格式审计

| Arm | GSM8K-100 | 说明 |
|---|---:|---|
| SFT-10.2 final | 11/100 | 主发布基线，max-new 200 |
| V39 math_cot | 15/100 | SFT-10.2 init、薄数据 |
| V41 math | 15/100 | raw base、V27-2x 算术配方；arith 65/198 但 math_extra 11/198 |
| V38 soup / SFT-Soup | 22/100 | 当前综合最好；full GSM8K 225/1319 = 17.06% |

**格式审计**（V41 math 的 GSM8K-100）：85 道错题中仅 **10** 道 gold 数字出现在 raw 输出任何位置、**77** 道包含 `####`；V38 soup 的 78 道错题中仅 **9** 道 gold 出现、26 道有 `####`。结论：主要不是“算对但抽取漏掉”的格式冤案，而是推理/计算错误。V42 仍以 `####` 格式 SFT；GRPO 的 format bonus 只占 0.1，避免为格式牺牲正确性。

## 1. SFT 数据与审计

构建：`ops/sft/_build_v42_gsm_clean.py`，随后 `ops/sft/_build_v33_mix.py` 生成 replay mix。

- domain：GSM8K EN train 7,473 + GSM8K CN train 1,500 + UltraData Math think 9,690；按包装后的 prompt 去重（删除 268）→ **18,659 行 / 4.02M token**。所有 prompt 统一包成 `问：...\n答：`。
- replay：28% target（safety/EQ、agent、English/fmt、v5 replay、creative、knowledge、fmt/halluc）→ 最终 **32,292 行 / 5.59M token**，domain_share 0.72。
- 训练 **4,000 步**，1×4096 下约 **2.93 epoch**（用户建议 2–3，取上界；用全量 GSM8K-1319 检验是否过拟合）。
- 审计：0 exact duplicate rows、0 eval hits；uv 兼容。源数据路径 `/root/autodl-tmp/quality_new_experts/v42/v42_gsm_{domain,mix}.jsonl`。
- 审计脚本：`ops/eval/_audit_v41_data.py`（eval 池口径见 [V41 报告](v41-v27style-experts-20261230.md) §1.2）。

## 2. 训练与评测

- 队列：`ops/eval/_v42_gsm_sft_queue.sh`（等 V41 math+tool 队列结束后启动）。
- init：raw base `/root/autodl-tmp/ckpt_a3/latest.pt`；输出 `/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt`。
- 超参：全参、4,000 步、lr 1e-6、warmup 150、pack 1 / batch 1 / seq 4096、`--no-replacement`、seed 1337。
- 评测：raw-base GSM8K-100 baseline → 训练后 610-v3en（监控）、GSM8K-100、**GSM8K full 1,319**。V42 队列统一 `--max-new 320`（历史 200；Math think 解答较长，防止截断）；`_external_gsm_run.py` 新增 `--max-new`，默认仍 200 以保持历史可比。
- 目标不是 610 总分；主判据是 GSM8K-100 与 full 1,319 的绝对提升，同时检查是否只记住训练集。

## 3. GRPO 预案（尚未启动）

- 观察到的风险：V42 SFT 已在 GSM8K train 上约 2.93 epoch，直接拿 train 做 GRPO 可能出现组内全对/全错（零方差，V36 旧坑）。因此先做采样探针，不直接训练。
- 训练池：`ops/sft/_build_v42_gsm_grpo_pool.py` 用官方 GSM8K EN train（7,473 题，gold 取 `####`，seed 20261230 shuffle；对 GSM8K-100/1319 精确重叠 **0**），写 `/root/autodl-tmp/quality_new_experts/v42/v42_gsm_en_train_pool.jsonl`。
- 探针：`ops/eval/_v42_gsm_probe.py` 对 SFT ckpt 采样 G=8、temp 0.9、top-p 0.95、max-new 320，记录 pass@G，输出 `gsm_probe_mixed.jsonl`（0 < pass < G）供短 GRPO pilot。先探 512 题；若 mixed 不足再扩大。
- 奖励：`ops/train/_rl_reward_gsm.py` —— 正确性严格对齐 GSM 评测的“最后一个数字”规则；格式奖励 0.1 仅给末尾 `#### <number>`；`reward = 1.0*correct + 0.1*format`，无 LLM judge。
- 起步配置（仅作预案）：SFT ckpt 同时作 policy 与 KL ref；`_grpo.py`，`--kl 0.04`（用户建议）、`--steps 150 --prompts 4 --group 8 --max-new 320 --micro-batch 2 --lr 1e-6`；一 pass 内不重复 prompt（需 mixed pool ≥600，否则降低步数/prompts）。不采用 LoRA r=64/lr 5e-5（本项目是全参 A800 训练，不适用）。
- 只有 SFT 在 GSM8K-100 上明确高于 raw base 且未坍塌时才考虑 GRPO；先看短 pilot 的 reward/advantage/跳过率与 GSM8K-100，避免盲目长训。脚本 `ops/eval/_v42_gsm_grpo_pilot_queue.sh`，**不自动启动**。

## 4. 结果

### 4.1 raw-base GSM8K-100（max-new 320）

- 11:19:47–11:25:37：**14/100**（greedy，max-new 320；`/root/autodl-tmp/eval/v42/v42_rawbase_gsm100_gsm8k.jsonl`）。
- 口径注意：历史 SFT-10.2 的 11/100、V41 math 15/100、V38 soup 22/100 是 max-new 200；这里 raw base 用 320，不能直接与 200-cap 数字比较。V42 SFT 必须超过同 cap 的 raw-base 14/100；后续如需严格横向比较，需用 320 重跑 SFT-10.2 / SFT-Soup。
- V42 SFT 11:25:37 开始（4000 步，raw base，5.59M mix）；训练中。答案 token 份额显示 Math think 52.6%、GSM8K EN 14.4%、GSM8K CN 3.2%——这是“GSM8K + Math think”配方，Math think 占 token 多数，需用 GSM8K-100/1319 判断是否真的转化为 GSM 应用题能力。

### 4.2 V42 SFT（`reasoning_v42_gsm_v27style.pt`，raw base）

- 训练：11:25:37→12:28:24（约 62.8 分钟），4000 步，末 loss **0.9154**，3,082 答案 tok/s；约 2.93 epoch。
- **610-v3en：345/610（56.6%）**（base 334、V41 math 335、V41 tool 344、SFT-Soup 354）；分维：agent 41、code 3、creative 17、english **41/50**（base 31）、eq 16、fmt 17、halluc 2、knowledge 85、reasoning 28（base 28）、safety 58、translation 37。英文分维提升最明显；reasoning 没有提升。**不是通用最强**，但 610-v3en 高于 base +11。
- **GSM8K-100（max-new 320）：16/100**（同 cap raw base 14/100）；历史 200-cap 的 SFT-10.2 11/100、V41 math 15/100、SFT-Soup 22/100 不可直接比较。相对 raw base 只 +2 题，100 题噪声大；需 full 1,319 判断。
- 100 题格式/误差审计：84 道错题中 66 道包含 `####`、12 道 gold 数字出现在 raw 任意位置；raw 长度中位 241 字符（raw base 309）。和 V41 math 一样，主要错误是推理/计算，不是格式抽取；SFT 让 `####` 更常见（raw base 错题中 47 道有 `####`）。
- **GSM8K full 1,319**：12:41:05→13:36:22（约 55.3 分钟）：**239/1319 = 18.12%**（max-new 320）。SFT-Soup 历史 full **225/1319 = 17.06%**（max-new 200）；V42 多 14 题但 cap 不同，只能算方向性，等 320-cap 的 SFT-Soup GSM100 参考。raw-base full 未跑。
- full 格式/误差：1080 道错题中 820 道包含 `####`、132 道 gold 数字出现在 raw 任意位置；raw 长度中位 246 字符。仍是推理/计算错误为主，不是抽取格式。
- 与 SFT-Soup full 的逐题重叠（同 1319 题，V42 320-cap vs SFT-Soup 200-cap，只作方向性）：both 118、V42-only 121、SFT-Soup-only 107、neither 973。V42 不只是“cap 更长”，它确实解出了 soup 错的 121 题，同时丢了 soup 对的 107 题；说明有互补性，但不能单靠 full 总分说它全面更强。
- 结论：V42 SFT 比 raw-base（GSM100 14→16）和历史 200-cap base（11/100）高，full 18.12% 也高于 SFT-Soup 200-cap full 17.06%，但**提升幅度有限、cap 不同、且 100 题只有 +2**；不能称“GSM 专用臂大成功”。610-v3en 345（+11 vs base）里 english/creative/safety 的提升也不全来自 GSM reasoning。GRPO 只在 train 探针 mixed prompts 足够且 full 结果仍值得时做短 pilot。

### 4.3 后续

- 已排队自动接力：V42 queue 结束 → IF6 soup eval（13:36:56 开始；610-v3en + CMMLU/IFEval-150 + BFCL-400 + GSM100-320）→ V42 probe（512 train prompts × G8，max-new 320；只做 pass-rate 采样，不训练）→ GSM refs（SFT-Soup @320、SFT-10.2 @320、V42 @200 的 GSM100）。日志 `/root/_dl/v43_if6_eval.log`、`/root/_dl/v42_gsm_probe.log`、`/root/_dl/v42_gsm_ref.log`。
- 若 probe 的 mixed prompts 足够（0 < pass < 8 至少可支撑一个短 pilot）且 full 结果有希望，再做短 GRPO；否则保留探针结果并转 V41 mt_en_clean / V31b aux-free / IF6 后续。

### 4.4 V42 train probe 与 GRPO pilot

- **train probe**：`ops/eval/_v42_gsm_probe.py` 对 512 个 GSM8K-EN train prompt（seed 20261230 shuffle 后的前 512）用 V42 SFT 采样 G=8、temp 0.9、top-p 0.95、max-new 320：**all_correct 4、all_wrong 253、mixed 255**（mixed 49.8%）；elapsed 1610s。说明 SFT 在 train 上仍大多全错，但约一半题组内存在正确/错误分化，有 GRPO 学习信号；组内全同的题会被跳过。
- **GRPO pilot**：14:39:50 启动；pool = 255 个 mixed prompts；`--steps 60 --prompts 4 --group 8 --max-new 320 --lr 1e-6 --kl 0.04 --clip 0.2 --temp 0.9 --top-p 0.95 --micro-batch 2`；SFT ckpt 同时作 policy/ref；一 pass 使用 240 个唯一 prompt（不重复）；奖励 `_rl_reward_gsm.py`（正确性 + 0.1 `####` 格式）。默认只评 610-v3en + GSM100（320-cap）；若 GSM100 有提升，再以 FULL=1 跑 full 1,319。
- 日志：`/root/_dl/v42_gsm_grpo_launch.log`、`/root/_dl/v42_gsm_grpo.log`；输出 `/root/autodl-tmp/experts_v23/reasoning_v42_gsm_grpo.pt`。结果待补。

### 4.5 GRPO pilot 结果（60 步）

- 训练：14:39:50→14:53:46（约 13.9 分钟），60 步；reward 按每 10 步记录：0.400 → 0.297 → 0.456 → 0.266 → 0.528 → **0.434**；`used` 基本 4/4（step30 为 3/4），没有整体零方差跳过；显存约 18.6–18.7G。loss 记录 0.0000 是 on-policy 组内优势均值为零的预期现象（V36 报告已有说明），不代表没梯度。
- **610-v3en：346/610**（SFT 345、base 334）；分维：agent 42、code 2、creative 16、english 42、eq 15、fmt 18、halluc 2、knowledge 86、reasoning 27、safety 59、translation 37。610 基本持平（+1），未见通用塌陷。
- **GSM8K-100（320-cap）：15/100**（SFT 16/100、raw base 14/100）——比 SFT 少 1 题，仍高于 raw base；100 题差异在噪声内。
- **结论：60 步短 GRPO 没有带来 GSM 提升，610 也基本持平**；按预设不跑 full 1,319。保留为“短 GRPO 无效/未见提升”的负结果。若以后继续，应先扩大 mixed prompts（如 probe 1024 题）并做更长 pilot；当前证据不支持继续烧算力。
- 输出：`/root/autodl-tmp/experts_v23/reasoning_v42_gsm_grpo.pt`（3.03GB）；日志/答卷在 `/root/_dl/v42_gsm_grpo.log`、`/root/autodl-tmp/eval/board/v42_gsm_grpo_610v3en*`、`/root/autodl-tmp/eval/v42/v42_gsm_grpo_100_gsm8k.jsonl`。

### 4.6 语义 / 语感 / 事实（v3en）

见 [10 臂语义/语感/事实报告](semantic-language-fact-610v3en-20261230.md)：

- V42 SFT：strict **242**、hist 269、lang_all 3.380、lang_prose 3.270、整体事实错误 31.3%、严格判对中事实错误 8.2%。
- V42 GRPO（60 步）：strict **236**、hist 265、lang_all 3.366、lang_prose 3.260、整体事实错误 32.5%、严格判对中事实错误 7.7%。
- 读法：**V42 SFT 的语感低于 base/soup/多数专家；60 步 GRPO 又把 strict 语义从 242 降到 236、lang 略降、事实错误略升，只是 rule 610 从 345 到 346。** 没有证据表明 V42/GRPO 改善了语言质量或事实可靠性；这与 GSM100 没有提升的结论一致。
