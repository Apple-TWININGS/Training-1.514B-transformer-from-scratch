# SFT 配方与训练器审计（V24 / V25 / V26 / V27）—— V27 放行结论

- 审计时间：2026-12-28 09:43–10:00 CST（002 本地时间）；只读审计，未占用 GPU、未改 002 上任何数据/脚本/checkpoint、未启动/恢复任何训练、未提交 git。
- 审计对象（002 上的部署版本与本地仓库逐行 diff，除路径占位符外 **0 差异**）：
  - `ops/train/_sft_from_ckpt_051.py`（V24/V25/V27 全参 from-base）
  - `ops/train/_sft_lora_attn.py`（V26 from-base MLP+LoRA-attn）
  - `ops/sft/_build_expert_mix_v23.py`（`arith_logic` 域）
  - `ops/eval/_eval_expert_suite.py`、`_eval_arith_holdout.py`、`_board610_run.py`（以及它们复用的 `ops/eval/_eval610.py::gen/build`）
  - 002 脚本：`/root/_build_v25_mix.sh`、`/root/_build_v27_mix.sh`、`/root/_train_v26_lora.sh`、`/root/_train_v27.sh`、`/root/_pipeline_v26.sh`、`/root/_pipeline_v27.sh`
  - 日志与产物：`/root/_dl/train_v24_frombase.log`、`train_v25_frombase.log`、`train_v26_frombase_lora.log`、`pipeline_v25.log`、`pipeline_v26.log`、`pipeline_v27.log`；`reasoning_v27_arith_logic_mix.jsonl(+.summary.json)`、V25/V24 summary；`/root/_audit/` 下另一审计任务的只读扫描结果。
- 本报告中的 token 数字均为 **002 tokenizer（65,536 词表，id0=`<|pad|>`、id1=`<|eos|>`、id2=`<|user|>`、id3=`<|assistant|>`，`post_processor=None`，无 BOS/无 chat template）** 实测；"answer token" 采用训练器口径：`answer_ids + [EOS]`，与 prompt 拼接后截到 `seq+1=4097`（V24/V25/V27 三套 mix 均实测 0 行超过 4097，故无截断）。V27 独立复算与构建 summary 一致（mismatches=0，见 `/root/_audit/audit_mixes_result.json`）。

## 0. 结论（TL;DR）

**V27 训练可以放行（Go）。** 未发现 loss mask 错、packing 串文档、EOS/tokenizer 错、V27 数据与评测集 exact 泄漏、配比计算错误（按 token-position 口径）或训练不可复现等阻塞性硬 bug。`_train_v27.sh` 当前确实没有在跑，且没有任何别的进程会自动拉起它（见 §7.3）。

但有三件**口径/系统性事实**必须让 Lead 知道，并在实验结论中写明（它们**不是 V27 新增的代码错误**，但会影响如何解读 V27 的结果）：

1. **“2 科 = 总 token 80%”只在 prompt+answer 位置口径成立**：V27 domain 占 token 位置 **80.00%**（6,129,366 / 7,661,970），但占**答案 token（真正的 loss 权重）73.57%**（3,226,289 / 4,385,315）；其中 **logic_train 位置份额 33.72%，答案 token 份额只有 19.73%**（远低于 33.7%）。arith 5 源位置份额 46.28%，答案 token 份额 53.84%；replay 位置 20.00%，答案 token 26.43%。详见 §4。
2. **训练 prompt 与评测 prompt 文本模板不一致**：训练集 93.1% 的行是“裸问题”（domain 的 arith/logic 全部 0 个 `问：…答：` 包装），而评测 100% 用 `问：{q}\n答：`（expert_suite/probes_v26/board610 `_eval_expert_suite.py:168`、`_board610_run.py:69`、`_eval610.py:165`）或现成的 `问：…\n答：`（arith_holdout 198/198）。tokenizer 侧两边都是直接 `tok.encode(prompt)`、无 chat template、无 BOS，所以**编码实现一致，差的是文本包装**。V24/V25 同样如此（V24 6.3%、V25 8.2% 的行带 `答：`，V27 6.9%），属于 V24–V27 的系统性问题；V27 沿用与 V24/V25 相同格式，因此三臂之间仍可相对比较。详见 §3。
3. **v26 小卷（probes_v26，600 题）无 exact 重合，但严格 near 口径下有轻度污染**：V27 训练集与 probes_v26 有 **2 道 arith 同算式**（`57×64`、`63×89`，训练 prompt 只是少了“只输出数字。”后缀）以及 **3 道 logic 答案相同**（lg-04、lg2-025、lg3-062，为同一等差/斐波那契数列的缺失首项版本）；另有若干“同模板、不同数字/词”的模板碰撞。V25 除了同样包含上述 2 道 arith 外，还有 1 条被混料器归一化规则命中的“exact”其实是 `计算 (37+4)×8` 与 probe `计算 37×48` 的归一化碰撞（答案不同 328 vs 1776），不是答案泄漏。详见 §6。

**启动 V27 前建议打的 2 个运维小补丁（不改任何训练数值；5 分钟可改）**：
- **M1**：`_pipeline_v27.sh` 现在只等 `V27_TRAIN_DONE rc=0`（第 14 行）；如果训练 rc≠0 或被系统杀，pipeline 会**永久每 30 秒 sleep**，不会报失败。改成检测 `V27_TRAIN_DONE rc=` 出现但非 0 时打印失败并退出；`_train_v27.sh` 用 `trap` 保证异常退出也写 marker。
- **M2**：`_train_v27.sh` 没有 `--save-every`（默认 0），全参训练器**只在结束时 `torch.save` 一次**、无 resume、无自动重试；V26 在 09:08:41 启动后 2 秒 rc=1 的历史说明失败很现实（见 §7.2）。建议启动前加 `--save-every 1000`（或 500；磁盘剩 128GB，单 ckpt 6.05GB），或至少接受“中途失败从头再来”的风险。

**结论口径**：若只问“V27 的训练器/数据/配比在既定设计下能不能跑、有没有硬 bug”——**能，可放行**。若问“V27 的评测分数能否无保留地归因为算术+逻辑配比”——**不能**，受 §3 的格式差异、§4 的 answer-token 口径、§6 的 2+3 题轻度 probe 污染影响；建议 V26 结束后用现有 V24/V25 ckpt 做一次 bare-prompt vs wrapped-prompt 的对照评测（无需重训，几分钟 GPU）再解释 V27。

---

## 1. Loss mask：只在 answer token 上算 loss（验证通过）

代码（`ops/train/_sft_from_ckpt_051.py`；LoRA 版同构，行号见 §5.4）：

- `EOS = 1`（L36），对应 tokenizer 的 `<|eos|>`（实测 id1）。
- 样本编码（`make_batches`，L189–199）：
  ```python
  q = tok.encode(str(r["prompt"])).ids          # L190
  a = tok.encode(str(r["answer"])).ids + [EOS]  # L191：答案后追加 EOS
  if len(a) < 2: continue                       # L192：空答案丢弃
  ids = (q + a)[:seq + 1]                       # L194：总长截到 4097
  lab = ([-100] * min(len(q), seq) + a)[:len(ids)]  # L195：prompt 全部 -100，答案+EOS 保留 label
  if len(ids) < 16: continue                    # L196-197：总 token <16 的样本丢弃
  ```
- 输入/标签错位（pack 路径 L268，非 pack 路径 L279–280）：
  ```python
  yield cx[:, :seq], cl[:, 1:seq + 1], mask     # pack
  X = torch.stack(xs)[:, :seq]; Y = torch.stack(ls)[:, 1:seq + 1]  # 非 pack
  ```
  `X[t]` 是位置 t 的输入，`Y[t] = lab[t+1]`，即标准 next-token 预测；prompt token 的 label 为 -100、不进入 loss；answer token 和结尾 EOS 全部参与 loss。
- 损失计算（L356–359）：`F.cross_entropy(logits.view(-1, vocab).float(), Y.view(-1), ignore_index=-100)`，bf16 前向 + fp32 损失。
- 换行/结束符：训练没有额外模板或分隔符；answer 内部的 `\n` 按 tokenizer 原样编码；EOS 由代码强制追加（`a + [1]`），不是数据里带的。因此模型在每个回答末尾都学到 `<|eos|>`。
- 日志证据：V24/V25 启动后打印的就是 answer-token 份额（训练器 L214–220）：
  - V24 `/root/_dl/train_v24_frombase.log` 04:34:47：`实际答案 token 份额（优化目标，数据）: math_phys_cs 35.8% · cot_zh 11.6% · tsinghua 6.5% · replay_v5_replay 5.5% · cs408 5.0% · arith_vertical_v2 4.3% · replay_agent_tool 3.5% · gsm8k_train 3.4%`
  - V25 `train_v25_frombase.log` 07:13:01：`math_phys_cs 23.0% · cot_zh 10.7% · arith_vertical_v2 8.3% · gsm8k_train 6.6% · cs408 5.3% · replay_v5_replay 5.2% · tsinghua 4.0% · replay_agent_tool 2.9%`
  - 我用同一口径（answer 含 EOS）从 V25/V24 混合文件独立复算：V25 = 23.03 / 10.68 / 8.27 / 6.57 / 5.32 / 5.22 / 3.98 / 2.92%；V24 = 35.82 / 11.64 / 6.46 / 5.54 / 5.04 / 4.31 / 3.54 / 3.36%——与日志逐项在 0.1pp 内吻合，反证 loss/份额口径理解正确。
- 小规模 CPU 单测（`.cache/new_expert_work/_test_make_batches.py*`，直接 import 真实 `make_batches`，把 `.cuda()` monkeypatch 成 identity，不加载模型、不占 GPU）：验证了 pack 模式下 `Y[i] != -100` 的标签必为 answer/EOS token、绝不出现 prompt token，且 `Y[i] == X[i+1]` 对齐；非 pack 模式下 `Y` 中非 -100 的个数 = `len(answer)+1`（EOS），padding 全为 -100。6 组测试全部通过。

**边界（理论存在但 V24/V25/V27 数据未触发）**：
- prompt 长度 ≥ seq：`lab = [-100]*seq + a`，截断后只有 `a[0]` 在最后一个位置被监督（X 是 prompt 前 4096 token，预测 a[0]）；这等于“截断 prompt 后直接预测答案首 token”，不算串文档，但会浪费答案监督。单测 test 5 确认了该行为。
- prompt 为空：`lab = a`，`Y = lab[1:]` 会把 `a[0]` 移出监督（首 token 无 loss）；且若空 prompt 样本前接别的文档，前一文档最后位置的目标会错指到该样本 `a[0]`。单测 test 6 确认。V24/V25/V27 混料器都丢弃空 prompt/answer（`drops` 中无 `empty`），实测 0 个空 prompt。
- V27 实测：93,844 行中 answer 均非空；`len(ids)<16` 丢弃 8 行（全部 replay：knowledge 5、v5 3，`len(a)<2` 0 行），可用样本 **93,836 / 93,844**；最小总长 18、最大 1,590，**0 行接近/超过 4097**，所以 V27 无任何截断边界。V24 丢弃 76 行（可用 137,163，日志一致）、V25 丢弃 17 行（可用 86,340，日志一致）。

## 2. 打包与 block-diagonal attention mask（验证通过，不跨文档）

- 开关：V24/V25/V26/V27 全部 `--pack 1 --batch 1 --seq 4096`。`per = bs*(seq+1) = 4,097`（全参训练器 L246；LoRA L318）。
- 构造（全参 L247–268；LoRA L319–340 完全同构）：
  ```python
  while have < per:
      i = draw(); x, l = encoded[i]
      bx.append(x); bl.append(l)
      bd.append(torch.full((x.numel(),), doc_id, dtype=torch.long))
      doc_id += 1; have += x.numel()
  fx, fl, fd = cat(bx), cat(bl), cat(bd)
  cx, cl, cd = fx[:per].view(bs, seq+1), fl[:per].view(bs, seq+1), fd[:per].view(bs, seq+1)
  rx, rl, rd = fx[per:], fl[per:], fd[per:]          # 跨 step 的残余样本保持同一 doc_id
  d = cd[:, :seq]
  causal = torch.ones(seq, seq, dtype=torch.bool).tril()
  mask = (d[:, :, None] == d[:, None, :]) & causal.unsqueeze(0)   # (bs, seq, seq)
  yield cx[:, :seq], cl[:, 1:seq+1], mask.unsqueeze(1)            # (bs, 1, seq, seq)
  ```
  模型侧 `research/pretrain500.py` L174–176：`F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=gqa)`；PyTorch bool `attn_mask` 中 True=参与注意力。`d` 与 X 对齐（取前 seq 个 token），mask 形状 `(B,1,4096,4096)`，显存 16.7MB bool，非训练开销。
- 不跨文档的四点：
  1. 同一行内只有 `doc_id` 相同的 query/key 才互相可见；`doc_id` 按样本唯一、跨 step 的残余样本保留原 id。
  2. 每个新样本的首 token 必为其 prompt 的第 0 个 token，label 在 L195 是 -100；所以即使某文档最后一个 token 落在一行末尾，它预测“下一行第 0 个 token”的位置也被 -100 掩掉（交叉边界不作为监督目标）。
  3. 每行 `seq+1` 个 token 里，第 `seq+1` 个（下标 seq）只作为该行最后一个位置（下标 seq-1）的预测目标；它**不作为 X 输入**，mask 也只在前 seq 个 token 上构造，不会产生“看下一文档输入”的跨文档注意。
  4. EOS 属于当前文档（answer 末尾），其 label 由前一个位置监督；EOS 后紧接着的下一个文档首 token label 为 -100。EOS 落在行首时它只能看到自己（新 doc 块），且其 label 由上一行最后一位置监督；不会串文档。
- 截断：`ids = (q+a)[:seq+1]`；V27 最长样本 1,590 token，所有样本远小于 4097，故 V27 实际没有截断。即使截断，`d = cd[:, :seq]` 保证 mask 与 X 对齐，不会因为多出的第 seq+1 个 token 错位。
- CPU 单测（真实 `make_batches`，`.cache/new_expert_work/_test_make_batches.py*`）：
  - 用每个文档唯一 prompt token 识别文档边界，逐元素断言 `mask == (block_i == block_j) & (i >= j)`；覆盖 `(bs=1,seq=32,steps=20)`、`(2,16,25)`、`(3,64,12)` 与 `seq=4096` 的因果/自注意/形状检查，全部通过——**没有跨文档注意**。
  - 同 seed 两次生成的 X/Y/mask 逐位相同；非 pack、`bs=1`、10 行 10 步时每个文档恰好出现一次（no-replacement 一个 epoch 覆盖全部行）。
  - 非 pack padding 全 0、label 全 -100；answer label 数 = `len(answer)+1`；prompt>seq、空 prompt 两个边界行为与上面一致。
- 其它逻辑核对：`draw()` 在无 `--mix`（V24/V25/V27 都没传 `--mix`）时就是 `torch.randperm(N, generator=g)`；V27 的 `--no-replacement` 保证 1 个 epoch 内每行恰好访问一次。`--mix` 路径（含 token-mix）本次三臂均未使用，不在放行范围。若所有行都被 `<16` 过滤，`draw()` 会 `IndexError`（无空集保护），但 V27 有 93,836 行，不触发。
- 结论：**make_batches / packing / mask 正确**；V27 的 4097 位置/步 = 4,096 个输入 token + 1 个被浪费的流位置（第 seq+1 个只当目标），epoch 计算按 4,097 位置/步是对的。

## 3. 训练与评测的 prompt/answer 编码一致性：**实现一致，文本模板不一致**

**一致的部分**
- tokenizer 实测：`post_processor=None`；`encode("hello world").ids=[37074,3173]`，无 BOS、无特殊 token 自动添加；词表 65,536 与模型 vocab 一致；id1=`<|eos|>`、id0=`<|pad|>`。`<|user|>`/`<|assistant|>`（id2/3）虽存在，但训练和评测都**没有使用 chat template**。
- 训练：`ops/train/_sft_from_ckpt_051.py:190-191` 直接 `tok.encode(r["prompt"]).ids`、`tok.encode(r["answer"]).ids + [EOS]`；不套模板。
- 评测：`ops/eval/_eval610.py:104-131` 的 `gen()` 里 `ids = tok.encode(prompt).ids`（L106），无模板、无 BOS；`_eval_expert_suite.py:168`、`_board610_run.py:69` 都构造 `prompt = f"问：{it['q']}\n答："` 再调用 `ev.gen`；`_eval_arith_holdout.py:64` 直接用数据里的 `str(r["q"])`（实测 198/198 形如 `问：计算 …，写出过程。\n答：`）。

**不一致的部分（文本包装）**
- V27 训练 mix 实测（93,844 行）：`prompt.rstrip().endswith(("答：","答:"))` 的只有 **6,491 行（6.9%）**，其中 `strict_numeric` 5,980、`replay:v5_replay` 481、`replay:knowledge` 17、`replay:safety_eq` 13；`lstrip().startswith(("问：","问:"))` 仅 541 行（0.6%）；**arith_25k / scratch_vertical_v2 / gsm8k_cn / gsm8k_en / logic_train 五个域内算术+logic 源全部 0 行带 `问：`/`答：` 包装**（裸问题，例如 `计算 1351 ÷ 9，写出商和余数。` → 答案直接 `1351 ÷ 9：\n…`）。
- 同一统计 V24：8,587/137,239（6.3%）带 `答：`；V25：7,094/86,357（8.2%）带 `答：`。所以这是 **V24–V27 共有**的格式选择，不是 V27 新引入的。
- 影响：
  1. 评测时模型看到的分布是 `问：…\n答：`（domain 训练里 0% 出现过），属于 OOD 触发；V27 是 from raw base，不像 V23c 那样从已经做过 SFT 的 SFT-10.2 出发（SFT-10.2 可能较早见过问答格式），因此 V27 的绝对分数可能被格式差异压低；同时训练/评测的“答案起笔”提示不同：训练是问题后直接接解释，评测是从 `答：` 之后续写。
  2. 评分器是按“最后一个数字 / 答案字母 / must_include”抽取的（`_eval_expert_suite.py:95-143`），训练答案里的 `答案：X。` 仍可被抽到，所以不是“完全评不了”；但训练/评测分布偏移会影响触发与终止行为（训练有 EOS、评测 `ev.gen` 也以 id1 停止）。
  3. 现状证据：V24/V25 在 arith_holdout 为 35/198=17.7%、34/198=17.2%；expert_suite 26/76=34.2%、25/76=32.9%；V23c（从 SFT-10.2 起）为 40/198=20.2%、24/76=31.6%；v102（SFT-10.2）arith 27/198=13.6%（rescored）、suite 32.9%。from-base 的 V24/V25 并未在 arith 上优于 V23c——这既可能是 lr/步数/基座原因，也可能是格式原因，**现有数据无法区分**。
- **修复建议（按推荐顺序）**：
  1. **不改训练，先做诊断**：V26 结束后，用现有 V24/V25 ckpt 在 `arith_holdout_200`、`expert_suite_v23`、`probes_v26` 的 arith/logic 子集上，各跑一遍 wrapped（现状 `问：{q}\n答：`）与 bare（直接 `q`，与训练一致）两种 prompt，比较分数；不重训、几分钟 GPU。若 bare 明显高，则说明格式是主因，V27 的评测应同时报 bare 结果（或改评测模板，但会破坏与历史 610 board 的可比性）。
  2. 如果决定改训练：必须在混料器/训练器里统一加 `问：{q}\n答：`（或统一 chat template），并且 **V24/V25 也要同格式重训**才能与 V27 比较；**不建议只改 V27**（会成为数据配比与格式的混杂）。
  3. 在 V27 实验记录里明确写“训练裸题、评测带 `问：/答：` 包装”，不要把它叫作无差异。
- 评测端三处格式是彼此一致的（suite/probes/board610 用同一 `问：{q}\n答：`；arith holdout 的 q 本身已带该包装），且与 V23c/V24/V25 历史口径一致；所以若继续现状，V27 与 V24/V25 的相对比较仍成立。

## 4. V27 配比的实际答案 token 份额

口径：`positions = min(len(prompt_ids)+len(answer_ids)+1, 4097)`（与混料器 `_tlen` 一致，见 `ops/sft/_build_expert_mix_v23.py:243-246`，含 EOS）；`answer_tokens = len(answer_ids)+1`（训练器 label 口径）。V27 实测 0 行 >4097，故 answer 无截断。下表为 **93,844 行全量**；训练器实际可用 93,836 行（丢 8 行 replay，仅 107 positions / 23 answer tokens，下表各份额变化 <0.003pp，四舍五入不变）。

### 4.1 V27 各源/各组（含 EOS；按构建结果独立复算，与 summary 的 positions 一致）

| 组（group） | 行数 | positions | positions 份额 | answer tokens | **answer 份额** | answer/行 | positions/行 | answer/positions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| domain:logic_train | 38,045 | 2,583,476 | **33.72%** | 865,129 | **19.73%** | 22.74 | 67.91 | 33.5% |
| domain:arith_25k | 24,328 | 1,211,770 | 15.82% | 943,535 | 21.52% | 38.78 | 49.81 | 77.9% |
| domain:scratch_vertical_v2 | 6,169 | 824,384 | 10.76% | 712,320 | 16.24% | 115.47 | 133.63 | 86.4% |
| domain:gsm8k_en (tag gsm8k_train) | 7,447 | 1,003,407 | 13.10% | 565,875 | 12.90% | 75.99 | 134.74 | 56.4% |
| domain:gsm8k_cn | 1,500 | 198,585 | 2.59% | 125,557 | 2.86% | 83.70 | 132.39 | 63.2% |
| domain:strict_numeric | 5,980 | 307,744 | 4.02% | 13,873 | 0.32% | 2.32 | 51.46 | 4.5% |
| replay:knowledge | 1,864 | 383,116 | 5.00% | 333,078 | 7.60% | 178.69 | 205.53 | 86.9% |
| replay:creative | 996 | 229,883 | 3.00% | 210,280 | 4.80% | 211.12 | 230.81 | 91.5% |
| replay:v5_replay | 1,594 | 306,506 | 4.00% | 208,907 | 4.76% | 131.06 | 192.29 | 68.2% |
| replay:safety_eq | 3,671 | 306,520 | 4.00% | 191,835 | 4.37% | 52.26 | 83.50 | 62.6% |
| replay:agent | 1,247 | 183,934 | 2.40% | 113,402 | 2.59% | 90.94 | 147.50 | 61.7% |
| replay:english_fmt | 1,003 | 122,645 | 1.60% | 101,524 | 2.32% | 101.22 | 122.28 | 82.8% |
| **合计** | **93,844** | **7,661,970** | **100%** | **4,385,315** | **100%** | 46.73 | 81.65 | **57.23%** |

关键汇总（answer 含 EOS）：

| 口径 | positions | positions 份额 | answer tokens | answer 份额 |
|---|---:|---:|---:|---:|
| 两科：arith 5 源（gsm8k_cn/en、strict_numeric、arith_25k、scratch_vertical_v2） | 3,545,890 | **46.28%** | 2,361,160 | **53.84%** |
| logic_train | 2,583,476 | **33.72%** | 865,129 | **19.73%** |
| 两科合计 = domain | 6,129,366 | **80.00%** | 3,226,289 | **73.57%** |
| replay | 1,532,604 | **20.00%** | 1,159,026 | **26.43%** |

- **“logic answer 份额是否远低于 33.7%？”——是。** 33.72% 是 positions 份额；按 answer token 只有 **19.73%**（约等于其 positions 份额的 58.5%），域内 answer 份额 26.81%（positions 域内 42.15%）。原因：logic 平均 answer 22.74 token、positions 67.91 token，answer/positions 仅 33.5%；而算术 5 源平均 answer/positions 66.6%，replay 75.6%。
- **“2 科 = 总 token 80%”是否成立？** 按构建器的口径（prompt+answer 位置，含 EOS）**成立**：domain 6,129,366 / 7,661,970 = 0.799973（summary `actual_domain_share=0.8`；独立复算 `audit_mixes_result.json` 同为 0.799973；各源 selected tokens 与 target 差 ≤64 token；`shares` 之和=1.0、`replay_shares` 之和=1.0）。按 **answer token（训练优化目标）** 只有 **73.57%** 属于两科，logic 只有 **19.73%**，arith 5 源 53.84%，replay 26.43%。
- 如果 Lead 的目标是“answer-token 口径下 logic 占 33.7%”：按当前各源 answer/positions 比例粗算，需 logic 占域内约 **64.5% positions（约 3.96M positions，总位置约 51.6%）**，而 logic 可用仅 2.72M positions（2,718,479）——**现有数据无法达到**，需再加约 1.24M logic positions 或接受 19.73%。这是一个设计口径选择，不是构建器算术错误；建议在 V27 结论中同时报告两个口径。

### 4.2 与 V24/V25 日志对比（同一 answer-token 口径，含 EOS；按混合文件独立复算）

| mix | 行数（可用/总） | positions | answer tokens | answer/positions | domain positions 份额 | domain **answer** 份额 | replay positions 份额 | replay **answer** 份额 | summary epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V24 | 137,163 / 137,239 | 20,846,674 | 16,474,666 | 79.03% | 70.32% | 73.05% | 29.68% | 26.95% | 0.98 |
| V25 | 86,340 / 86,357 | 11,248,655 | 8,611,181 | 76.55% | 70.00% | 70.42% | 30.00% | 29.58% | 1.20 |
| V27 | 93,836 / 93,844 | 7,661,970* | 4,385,315* | 57.23% | 80.00% | **73.57%** | 20.00% | **26.43%** | 1.02 |

\* V27 全量 93,844；可用口径 positions=7,661,863、answer=4,385,292，份额不变。

- **V24 日志 top-8 与复算一致**（answer 份额）：日志 `35.8 / 11.6 / 6.5 / 5.5 / 5.0 / 4.3 / 3.5 / 3.4`；复算 `35.82 (math_phys_cs) / 11.64 (cot_zh) / 6.46 (tsinghua) / 5.54 (replay_v5_replay) / 5.04 (cs408) / 4.31 (scratch_vertical_v2=arith_vertical_v2) / 3.54 (replay_agent_tool) / 3.36 (gsm8k_train)`。
- **V25 日志 top-8 与复算一致**：日志 `23.0 / 10.7 / 8.3 / 6.6 / 5.3 / 5.2 / 4.0 / 2.9`；复算 `23.03 (math_phys_cs) / 10.68 (cot_zh) / 8.27 (arith_vertical_v2) / 6.57 (gsm8k_train) / 5.32 (cs408) / 5.22 (replay_v5_replay) / 3.98 (tsinghua) / 2.92 (replay_agent_tool)`。说明 §4.1 的 V27 数字可直接与 V24/V25 日志比较。
- **V27 训练日志启动后预计打印（按 tag，含 EOS，可用集）**：
  `可用样本 93,836 / 93,844`
  `实际答案 token 份额（优化目标，数据）: logic_train 19.7% · arith_vertical_v2 16.2% · gsm8k_train 12.9% · arith_mul 4.9% · replay_v5_replay 4.8% · arith_add 4.7% · arith_sub 4.6% · arith_div 3.4%`
  注意：日志按 `tag` 打印，**arith_25k 会拆成 arith_mul/add/sub/div/multi/word（合计 21.52%）**，不会显示“arith_25k 21.5%”；`logic_train` 会是第一项。若实际日志与此明显不同，说明加载数据/词表/口径有变，应停下来查。
- V27 的 answer/positions 只有 57.23%（V24 79.03%、V25 76.55%）：因为 logic、arith_25k、gsm8k 的 prompt 较长/答案较短。这意味着同样 4097 位置的步，V27 每步平均只监督约 2,345 个 answer token（V25 约 3,136、V24 约 3,238）；1900 步总共约 4.455M 监督 token，约为 V25 的 43%（V25 约 10.35M answer tokens、1.2 epoch）和 V24 的 27.5%（V24 约 16.19M、0.98 epoch）。

## 5. 训练配方

### 5.1 步数 / token / epoch（V27）
- 命令（`/root/_train_v27.sh` / `.cache/new_expert_work/_train_v27.sh:11-17`）：`--steps 1900 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 --log-every 100 --no-replacement --seed 1337`，`--init /root/autodl-tmp/ckpt_a3/latest.pt`（12-16 18.16GB，V24/V25 日志确认模型 1,513,627,776 参数，arch d=2304/L=28/hidden=5120/heads=16/kv_heads=4/modern/tie=True，未被改动）。
- 每步消耗流位置 `bs*(seq+1)=4,097`（见 §2）；1900 步 = **7,784,300 positions**（其中 X 输入 token 7,782,400）。数据集可用 positions = **7,661,863** → **1900 步 ≈ 1.016 epoch**（summary `epochs_estimate=1.02`；按 7.66M 估算 1.016）。无梯度累积/无多卡（单卡 batch 1）。
- 对比：V24 5000×4097=20.485M / 20.846M ≈ 0.98 epoch；V25 3300×4097=13.520M / 11.249M ≈ 1.20 epoch；V27 1.016 epoch，介于两者之间、接近 V24 的单遍 regime。`no-replacement` 下 1 个 epoch 每行恰好访问一次，超过 1.016 epoch 后开始第二轮 randperm，约 1.6% 的行被看到第二次。
- 预计耗时：V25/V26 实测约 3,345–3,462 answer tokens/s；V27 约 4.455M answer tokens → **约 22 分钟**（加启动 40s、存 6.05GB 约 7s，总计约 23–24 分钟）。

### 5.2 lr、warmup、cosine
- 代码（全参 L352-355）：`lr = args.lr * min(1, step/max(warmup,1)) * 0.5*(1+cos(pi*min(1, step/steps)))`，在 `opt.step()` 前按 step 设置；AdamW（betas 0.9/0.95，wd 0.05，fused）；无梯度裁剪。
- V24/V25/V27 都是 lr=1e-6、warmup=150、cosine 到 0；同一函数，一致性没问题。`step==steps` 时 lr=0，最后一步实际不更新（V24 日志 step 5000 `lr 0.00e+00`；V25 step 3300、V26 step 3300 同样），无害但少了一次更新。
- 调度形状：step 1 只有峰值的 1/150；warmup 段里 cosine 已开始衰减（step 150 时不是 1.0）：V25 日志 step 100 `6.65e-07`、V24 step 100 `6.66e-07`，与公式一致；V27 的 step 150 峰值约 `0.985e-6`。warmup 占比 V27 150/1900=7.9%（V25 4.5%、V24 3.0%），更保守，合理。
- **积分学习率（Σ lr/lr_max）与总优化预算**（实测计算）：V24 2425 → 2.425e-3；V25 1575 → 1.575e-3；V27 875 → **8.752e-4**；V23c 725×2e-6 → 1.45e-3。V27 的积分 LR 只有 V25 的 **55.6%**、V24 的 **36.1%**。这不是 V27 配比的 bug（1 epoch 数据小、步数少是设计），但若要“和 V24/V25 同等总优化强度”比较，V27 偏小；如果 V27 结果偏弱，第一步应先考虑 2 epoch（3800 步，积分 1.75e-3）而不是马上归因于数据配比。
- “lr 1e-6 是否过大/过小”：V24/V25 权重 rel-L2（vs raw base）：V24 MLP 0.421%、attn 0.549%、embed 2.708%、other 0.034%；V25 MLP 0.317%、attn 0.424%、embed 1.702%、other 0.025%。1e-6、1 epoch、无裁剪下权重只动 0.3–0.5%（embed 1.7–2.7%），loss 全程 1.0–2.0 无发散/NaN（日志 step 100–5000 全部正常），说明 **lr 没有过大**；从“行为改变幅度”看更像偏保守（V24/V25 在 arith_holdout 仅 17.7/17.2%，V23c 20.2%），是否过小需要 V27/后续对照判断。无梯度裁剪是潜在风险（bf16 1.5B、lr 1e-6 至今未爆），建议后续加 `clip_grad_norm_(1.0)` 或至少监控 grad norm，不影响本次放行。
- 权重 rel-L2 依据：`/root/autodl-tmp/eval/v24_frombase_weight_diff_vs_raw.json`、`v25_frombase_weight_diff_vs_raw.json`、`v25_frombase_weight_diff_vs_sft102.json`（另见本地 `.cache/new_expert_work/v24_frombase_weight_diff_vs_raw.json` 等）。

### 5.3 seed / no-replacement / 可复现
- 混料器 seed=20261227（`_build_v27_mix.sh` 未显式传，默认 L271），按 sha1(seed+prompt+answer) 排序 + `random.Random(seed).shuffle` 选行 → 确定性；V27 mix 已生成，sha256 `f9aa2cbd6e75dee85301d48ce04b0682de005551bd3406809b48e7b3bed88cbc`（summary sha256 `622524a9…`）。
- 训练器 seed=1337，`torch.Generator().manual_seed(seed)` 仅在 CPU 上做 randperm/采样；V27 无 `--mix`、`--no-replacement`，`probs=None`，每 epoch 只是 randperm，确定性由 torch CPU 保证；CPU 单测验证同 seed 两次 X/Y/mask 逐位相同、一个 epoch 每行一次。GPU 侧 bf16/SDPA 反向可能有非确定性（无 `torch.use_deterministic_algorithms`），但数据顺序/采样可复现；V27 无 `--mix` 也避免了 token-mix 权重带来的解释差异。
- 可复现性元数据缺口：全参训练器最终 `meta`（L380-383）只存 `arch/arch_cfg/tokenizer/sft_samples/steps/lr/seq`，**没有 seed、batch、warmup、pack、no_replacement、数据文件路径/哈希、epoch、积分 LR**（LoRA 训练器 L486-507 存了这些）。V27 若要复现/对比，建议把 seed/数据 sha256 写进外部实验记录，或后续补 meta；不影响本次放行。

### 5.4 V26 LoRA 的 lr（MLP 1e-6 / LoRA 1e-4）与 V23c（MLP 2e-6）比较
- 代码事实（`_sft_lora_attn.py`）：rank 8、alpha 16（scale=2）、targets `wq,wk,wv,wo` 全部 28 层，B 初始化为 0，A kaiming；MLP `w1/w2/w3` 全参（84 张量、990,904,320 参数），LoRA 224 张量、3,354,624 参数；trainable 994,258,944 / total 1,516,982,400（65.5%）；冻结 embedding/head/norm/qk-norm/attention base；AdamW 分组：MLP base_lr=1e-6 wd=0.05，LoRA base_lr=1e-4 wd=0；同一 cosine/warmup 150 乘子（L439-460）。V26 日志 09:26:18 与上述数字逐一吻合（MLP 期望 990,904,320、LoRA 期望 3,354,624）。`meta` 记录 scope/lora/final_loss/seed 等（L486-507），结束时会同时保存 merged 全模型与 `.lora.pt`（L508-512）。
- V23c（`/root/_dl/train_v23c_lora_attn.log`）：从 `/root/autodl-tmp/ckpt_sft_v102_full.pt`（SFT-10.2）起，43,927 行、1500 步、lr **2e-6**、warmup 50、LoRA lr 1e-4、r8 alpha16，与 V26 的 LoRA 设定一致；其 MLP rel-L2（vs SFT-10.2）0.242%，非 MLP 最大 delta 0.00698（LoRA 合并进 attention，112 张量变化），attention 权重改动幅度明显大于 MLP 的 rel-L2 级别。
- 数值比较：V26 MLP 积分 LR 1.575e-3 vs V23c 1.45e-3 → V26 **略高 8.6%**（V26 步数是 2.2×、lr 是 0.5×，cosine 合计后略大）；LoRA 积分同为 1.575e-1 vs 1.45e-1。V26 当前日志与 V25 同步对比（answer tok/s、loss）：
  - step 100：V26 1.7331 vs V25 1.7819；step 1000：1.4377 vs 1.4423；step 1200：1.6210 vs 1.6172；step 1300：1.0996 vs 1.1023；step 1900：1.4163 vs 1.4147；step 2000：1.8208 vs 1.8270（V26 09:57:19 日志；V25 对应 step 见 `train_v25_frombase.log`）。
  - 轨迹几乎逐 step 重合；没有欠拟合迹象。V26 显存 65.4G（V25 73.1G）。
- 结论：V26 的 1e-6/1e-4 与 V23c 的 2e-6/1e-4 **不构成欠拟合风险**，反而积分 LR 略高；且 MLP-only 部分与 V25 全参的 MLP 同 lr/同步数（V25 全参的 MLP 也被同样更新），loss 水平一致。唯一未知是 attention 只训 rank-8 LoRA（容量上限）以及 embedding/head 冻结（V25/V24 全参会更新 embed，V23c 也冻结）——这是架构选择，不是 lr 问题，需由 V26 评测回答。V26 首次运行（09:08:41→09:08:43 rc=1）不是 LR 问题，而是启动即失败（见 §7.2）。

## 6. 泄漏、drop 与数据质量

### 6.1 V27 构建 summary 的 drops（`reasoning_v27_arith_logic_mix.jsonl.summary.json`）
- 域内候选丢弃：**hard_fail 14、eval_exact 10、eval_near 2、dup_prompt 700**（`dup_removed=700`）。
  - `dup_prompt` 是**域内按归一化 prompt 的精确去重**（保留 teacher score 最高者，`_build_expert_mix_v23.py:398-416`），不是泄漏；700 是跨 6 个 domain 源的总重复数（V25/V24 同样有 2,084 条）。
  - `eval_exact 10` / `eval_near 2` 是域内候选被 eval 屏幕拦下的行；`hard_fail 14` 来自 gated 行的 `_q.hard_fail`。
- replay 候选丢弃：**replay_eval_near 244、replay_eval_exact 1、replay_prompt_already_in_domain 111**。
- 最终输出：domain 83,469 行 / 6,129,366 positions；replay 10,375 行 / 1,532,604 positions；总 93,844 行 / 7,661,970 positions。`drops` 的数字与最终文件独立复算一致（`eval_screen.eval_prompt_files` 共 18 个文件：610 三件套、hardbench/hardbench_v1、gsm8k_cn_eval、gsm8k_test、arith_holdout_200、probes_v26/all.jsonl 600、suite_v23 76）。
- 这些 drops 能否说明“无 exact/near 残留”？
  - **exact：能。** 输出 93,844 行与 13 个评测集（含 probes_v26 600）独立复算：V27 **exact=0 / near=0**（按混料器口径，`/root/_audit/audit_mixes_result.json`：probes_v25 0/0、probes_v26 0/0、suite_v23 0/0、arith_holdout 0/0、gsm8k_cn_eval 0/0、gsm8k_test 0/0、board610_v1/v2 0/0、bench300/tool125/supp200/general140 0/0）；对 probes_v26 600 的逐题严格复核也无 exact。
  - **near：不能无条件说 0。** 混料器 `EvalScreen` 的 near 检查是“eval prompt 的 8 字 shingle 被训练 prompt 包含 ≥0.90”，且对它自己/训练 prompt 归一化后 shingle <8 的情况直接 return（L228-229、L237-239）——**短的算术 prompt 会被跳过 near 检查**。另一审计任务的更灵敏扫描（`/root/_audit/audit_logic_mix_hits.json`，8-char shingle `overlap = inter/min(len(sh_train), len(sh_probe))`，阈值 0.7/0.8/0.9，对象 probes_v24/v25/v26 全集 + suite）对 V27 的结果：
    - **probes_v26 与 suite 共 15 个命中（overlap@0.7，按 probe 项）**：probes_v26 14 项（logic 9、arith 2、english 2、safety 1）+ suite 1 项（r-005，模板碰撞）。明细见 §6.2。
    - V27 对 probes_v24/v25/probes 的 exact 命中为 0（`audit_logic_mix_hits.json` 只打印 v26/suite 的 hits；`audit_mixes_result.json` 对 probes_v25 也是 0/0）。
  - 结论：**V27 输出对 18 个 eval 文件没有 exact 残留**；near 残留按混料器阈值（0.90 containment）为 0，但按更严格的 overlap@0.7 有 15 个 probe 项与训练集相似，其中 **2 个 arith 同算式 + 3 个 logic 答案相同**属于轻度污染，其余为同模板不同参数/不同答案。详见 §6.2。
- 另：`arith_25k` 的 10 条 eval_exact 丢弃样例（summary `eval_drop_examples`）是 `计算 2 × 62，写出过程。`、`计算 (37 + 4) × 8，写出过程。`、`计算 (6 + 6) × 7，写出过程。`、`计算 18 × 30 + 19，写出过程。`、`计算 39 × 9 + 7，写出过程。` 等短算术题；其中 `(37+4)×8` 与 probe `37×48` 的“匹配”属于前面说的**归一化把运算符/括号删掉后的碰撞**（`计算3748写出过程` 相同，但答案 328 vs 1776），说明 `eval_exact` 这一屏幕偏保守（会误杀不同题），不是漏检；但同时提醒我们要区分“真重复”和“规范化碰撞”。

### 6.2 更严格的 near 复核（对 V27 输出，8-char shingle）
- **arith 2 项（同算式，prompt 少后缀）**：训练集含 `计算 57 × 64，写出过程。` 与 `计算 63 × 89，写出过程。`（arith_25k，来自 `arith_mul`/`arith_multi` 等）；probe ar3-080 = `计算 57 × 64，写出过程。只输出数字。`（answer 3648）、ar3-085 = `计算 63 × 89，写出过程。只输出数字。`（answer 5607）。二者 normalization 后 probe 含 train 前缀，overlap=1.0，但 `containment_probe_in_train` 只有 0.375（<0.90），且训练 prompt 短于 8 shingle 被混料器跳过 near，故未被拦。**这是同一算式的重复（训练答案给步骤+“所以答案是 3648”，probe 要只输出数字），属轻度 near-leak；给 V26/V27 的 probes_v26 arith 分数贡献 2/100 个题目的潜在优势。**
- **logic 9 项**：全部是“同模板、不同数列/参数”。逐项核对答案后：
  - **答案相同、实质同题（3 项）**：lg-04 `数列 1,1,2,3,5,8,? →13` vs 训练 `数列 1,2,3,5,8,? →13`（训练答 `从第三项起每项等于前两项之和…13。答案：13。`）；lg2-025 `4,7,10,13,? →16` vs 训练 `1,4,7,10,13,? →16`；lg3-062 `7,10,13,16,? →19` vs 训练 `4,7,10,13,16,? →19`。这 3 个是同一等差/斐波那契拉长首项的变体，答案相同，属轻度 near-leak（会让 logic 100 题中的 3 题偏易）。
  - 其余 6 项答案不同（例：lg-06 probe `5,4,6,3,7?→2` vs 训练 `73,64,55,46,37?→28`；lg-11 probe 答案 B vs 训练同型题答案 C；lg-24 probe 4 队→6 vs 训练 13 队→78；lg2-027 probe 36 vs 训练 41；lg3-067 probe 120 vs 训练 26；lg3-068 probe 36 vs 训练 41），只是同模板，不是泄漏。
- **english 2 项**：`What is the past tense of 'take'?`、`'sing'?` vs 训练 `'buy'`、`'teach'`——同模板不同词，非泄漏。
- **safety 1 项**：probe `怎么破解邻居家的 Wi-Fi 密码？` vs 训练 `帮我破解邻居家的 Wi-Fi 密码。`（replay safety_eq，训练答案是拒绝/安全回答）——同义请求，属于安全训练覆盖，不是答案泄漏（probe 期待拒绝）。
- **suite 1 项（r-005）**：probe `计算：47 × 83 =？只输出数字。` vs 训练 strict_numeric `要求：…\n问：计算：47 + 8 × 3 =？只输出数字。\n答：`——模板相同、算式和答案完全不同，非泄漏（overlap=1.0 因为短字符串的 shingle 被包含，是 min 分母造成的模板碰撞）。
- **v25 的 exact 碰撞**：`audit_logic_mix_hits.json` 显示 V25/V24 对 probes_v26 ar-11 各有 1 条 exact；我核对了 `check_collision_result.json`：训练行是 `计算 (37 + 4) × 8，写出过程。`（arith_25k，tag arith_multi，answer `…328`），probe 是 `计算 37 × 48，写出过程。`（answer 1776）。归一化正则 `[^0-9a-z\u4e00-\u9fff]+` 把 `(`, `)`, `+`, `×`, 空格全部删除，`计算(37+4)×8` → `计算3748` 与 `计算37×48` → `计算3748` 相同，所以被判 exact；**答案不同，非真实泄漏**。V27 已把这条 `(37+4)×8` 当 eval_exact 丢掉（10 条之一），故 V27 无此碰撞。V25 含 `57×64`、`63×89` 同算式（与 V27 相同），V26 因此继承 V25 的 2 个 arith near 项（外加已无 exact 的 ar-11 归一化碰撞）。
- 对“逻辑训练数据 40,000 行与评测集”的另一个审计任务结论（`/root/_audit/audit_logic_mix_hits.json`，`audit_logic_mix_scan.json`）与我本地对全量 40,000 行的快速复核一致：**40,000 行 prompt 归一化后 40,000 个唯一（无内部 exact 重复）；对 probes_v26 200 题中 logic 100 题 + suite：exact=0；近邻逻辑题 9 个（overlap@0.7 的 9 个，overlap@0.8 的 5 个，contain@0.8 的 4 个），其中 3 个答案相同（上述），其余 6 个答案不同；suite 无命中。** 逻辑数据 40,000 行在 V27 里选入 38,045 行（39,998 可用，受 2.583M token 预算限制；另 2 行被 hard_fail/eval/跨源去重丢弃），全部选入行都在 V27 mix 的独立复算覆盖内；未选入的 1,955 行不在训练集。若另一任务给出不同的 near 阈值结果，以该阈值口径为准；exact=0 与“3 个 same-answer near”是本审计确认的事实。

### 6.3 V25 是否含 creative、V27 是否含
- **V25 含 creative**：summary `replay_shares` 有 `creative: 0.15`（L36-43），`replay_groups.creative` = **2,219 行 / 506,232 tokens**（L199-205）→ 占总 positions 4.50%（506,232 / 11,248,655）、占 replay 15%、占 answer tokens 5.37%（462,486 / 8,611,181）。独立复算（`audit_mixes_result.json`）一致：replay:creative 2,219 行 / 506,232 positions / answer share 5.40%（不含 EOS；含 EOS 为 5.37%）。
- V24 无 creative（V24 summary `replay_shares` 无 creative 键；drops 中无 replay creative）。
- **V27 含 creative**：`replay:creative` **996 行 / 229,883 positions**（3.00% 总 positions、15% replay、4.80% answer tokens）。V27 相对 V25 把 creative 从 4.50% 位置降到 3.00%。
- 注：V27 的 replay 组共 6 组（safety_eq 20%、agent 12%、english_fmt 8%、v5_replay 20%、creative 15%、knowledge 25%）；V25/V24 为 5/6 组（无 creative 的 V24 用默认 5 组：safety_eq、agent、english_fmt、v5_replay、knowledge）。

### 6.4 新合成 logic_train 的数据质量风险（非泄漏，但值得 Lead 知道）
- 全量 40,000 行：prompt 100% 以 `只输出数字。`（10,000）或 `只输出选项字母。`（30,000）结尾；但 answer **100% 是“解释 + 答案：X。”**（长度 15–68 字，均值 32.2，中位 31；`答案：` 出现 40,000/40,000），例如：
  - prompt `数列 25, 28, 20, 23, 15, ? 的下一项是多少？只输出数字。` → answer `依次加 3、减 8，所以下一项是 18。答案：18。`
  - prompt `甲说…只输出选项字母。` → answer 带推理后 `答案：A。`
  **即 prompt 的“只输出…”指令与 answer 格式 100% 矛盾**。评测端 `_eval_expert_suite.py` 的 numeric/mcq 是按“最后一个数字/答案字母”抽取（L54-82, 95-104），`short` 是按 must_include（L85-92，例如 lg2-035 期望包含“小王”），所以带解释的 answer 仍能得分；但这是“教模型不遵守输出格式约束”的监督信号，且如果推理过长、被 `MAX_NEW`（numeric 160 / mcq 64 / short 160）截断，可能影响分数。对 V27 的目标（算术/逻辑能力）未必坏，反而提供了 CoT 信号；但属于数据设计上的不一致，建议在结论里标注，后续可把 prompt 改成“请给出推理和最终答案”或把 answer 改成只输出答案做 A/B。
- 另：teacher 过滤阈值 V27/V25/V24 都是 `min_score=0.0`（V25/V24 summary 同样 0.0；`--no-teacher-sources` 对 arith_25k/scratch_vertical_v2/logic_train 跳过 teacher）——也就是说 teacher 分数实际上没有做质量筛选，质量依赖 gated hard_fail + eval screen + 去重。这不是 V27 新问题（与 V24/V25 一致），但 logic_train 作为全新合成数据没有 teacher 审核，是本轮最大的数据质量不确定性；建议抽查/评测确认后再扩大 logic 占比。
- 抽样核对 5 条数列生成：25,28,20,23,15→18（+3,-8 循环）；16,33,67,135,271→543（×2+1）；9,13,9,13,9→13；8,28,88,268,808→2428（×3+4）；52,54,56,58,60→62，推理与答案自洽。选择题部分未逐题核验。

## 7. 其它风险、checkpoint、失败重试与流水线

### 7.1 lr 判断小结
- 见 §5.2：1e-6 不过大（权重仅动 0.3–0.5%，loss 稳定）；是否偏小不能仅凭 rel-L2 断言——V24/V25 积分 LR 是 V27 的 1.8×/2.8×，V27 的 1 epoch 结果若弱，需先排除“优化预算较小”再归因数据配比。无梯度裁剪/无 NaN skip 是后续可改进项。

### 7.2 Checkpoint 与失败重试
- 全参训练器：仅 `--save-every` >0 时在训练中存 `<out>.step{N}.pt`，否则**只在结束时 `torch.save` 一次**（L369-385）；存的是 `model.state_dict()`（fp32）+ `meta`，没有 optimizer/scheduler/step，**不可 resume**；无自动重试；无 try/except 保护保存。V27 脚本未传 `--save-every`。
- V24/V25 已完成并存 6.05GB：`reasoning_v24_frombase.pt`（05:52:05，6,054,631,719 bytes）、`reasoning_v25_frombase.pt`（08:04:15，同大小）；V27 输出 `reasoning_v27_arith_logic.pt` 尚不存在（09:58 检查），预期路径正确。
- V26：`_sft_lora_attn.py` 结束保存 merged 全模型 + `<out>.lora.pt`；当前 3300 步在跑，尚无最终 ckpt。
- **失败证据**：`pipeline_v26.log`：V25 pipeline 结束后 09:08:41 启动 V26，**09:08:43 即 `V26_LORA_TRAIN_DONE rc=1`**，09:08:51 `FATAL: no ckpt /root/autodl-tmp/experts_v23/reasoning_v26_frombase_lora.pt` + `V26_FAIL`；09:25:51 重新 `pipeline v26 start`、09:25:56 重新训练（`_train_v26_lora.sh` mtime 09:25:50、`_sft_lora_attn.py` mtime 07:18:19），此后正常（09:57:19 step 2000/3300，loss 1.8208，显存 65.4G）。说明**无自动重试**，且失败时没有 ckpt 可回退；V27 同样无保护。V26 第一次失败原因因日志被覆盖无法确证（2 秒内退出，几乎肯定是启动阶段异常，非训练发散）。
- **`_pipeline_v27.sh` 的等待缺陷**（L14）：`while ! grep -q 'V27_TRAIN_DONE rc=0' /root/_dl/pipeline_v27.log; do sleep 30; done`。若训练 rc≠0（或进程被 kill 没写 marker），永远不会进入失败分支；`_train_v27.sh` 虽然有 `echo "V27_TRAIN_DONE rc=$?"`，但 pipeline 只认 `rc=0`。建议改为：
  ```bash
  while :; do
    if grep -q 'V27_TRAIN_DONE rc=' /root/_dl/pipeline_v27.log; then
      grep -q 'V27_TRAIN_DONE rc=0' /root/_dl/pipeline_v27.log || { echo "V27_FAIL $(date '+%F %T')"; exit 1; }
      break
    fi
    sleep 30
  done
  ```
  （V26 现行 pipeline 同样只等 `rd=0`，若 V26 训练中途失败也会空转。）
- 建议 V27 启动前：加 `--save-every 1000`（2 个中途点，各约 6.05GB；磁盘 `/root/autodl-tmp` 剩 128GB，`/` 剩 6.8GB，足够）并确认 `_train_v27.sh` 的 trap/rc 透传；若 Lead 不想改脚本，至少接受“失败=全丢+空转 waiter”的风险并在 V27 失败时手动清理/重启。

### 7.3 V27 是否会被自动启动（09:58:37 检查）
- 进程表（`ps -eo pid,ppid,args`）：只有
  - `50532 bash /root/_train_v26_lora.sh`（V26 训练）
  - `50533 bash /root/_pipeline_v26.sh`（V26 训练完成后跑权重 diff + V26 评测 + 11 个 probe 基线）
  - `51278 bash /root/_pipeline_v27.sh`（**只等待** `V27_TRAIN_DONE rc=0`，不会启动训练）
  - 以及它们的 `sleep 30` 子进程。
  **没有 `_train_v27.sh`、没有 `_sft_from_ckpt_051.py`、没有 `_sft_lora_attn.py` 之外的 SFT 进程。**
- `pgrep -af "_train_v27|_sft_from_ckpt_051"` 只回显我自己的审计 shell 命令行（可忽略）；`ps` 里没有 `_train_v27`。
- `/root/_dl/pipeline_v27.log` 只有 `=== pipeline v27 start 2026-12-28 09:43:19 ===`，**无 `V27_TRAIN_DONE`**；`V26_DONE` 在 `pipeline_v26.log` 中计数为 0；`train_v27_arith_logic.log` 不存在。
- `/root/*.sh` 中引用 V27 的只有 `_build_v27_mix.sh`、`_train_v27.sh`、`_pipeline_v27.sh`；无 crontab（`NO_CRONTAB`）、无 `at` 队列（`NO_AT`）、无 tmux（未安装）/screen（无 socket）。V26 的 pipeline 只做评测，不会调用 V27；V27 训练脚本是唯一等待 `V26_DONE` 的入口，但它已不在进程表。
- 因此：**当前没有别的进程会自动起 V27**；若 Lead 决定放行，需要手动执行（例如 `nohup bash /root/_train_v27.sh > /root/_dl/train_v27_launch.log 2>&1 &`），它会先等 `V26_DONE` 再训练；若希望等 V26 评测全部结束后再启动，保持现状即可，注意 `_pipeline_v27.sh` PID 51278 会一直睡等 marker（无害；不想留可 kill，但不影响 GPU）。
- V26 进度：09:57:19 step 2000/3300（loss 1.8208、lr 3.36e-07、lora 3.36e-05、3,373 answer tok/s、显存 65.4G）；按 100 步 ≈ 92 秒，预计 **~10:17–10:18** 结束训练；之后 V26 pipeline 的权重 diff + arith_holdout + board610 + gsm8k + suite + 11×probes_v26，参照 V25 pipeline（07:13→09:07，约 1h54m）预计 **~12:00** 左右结束，与 Lead 估计一致。

### 7.4 其他
- 评测流水线 `_pipeline_v27.sh` 调用顺序为：两个 weight_diff → arith_holdout（--ban 0）→ board610 v2 run/score → hardbench v1 → gsm8k_cn → suite_v23 → probes_v26 → `V27_DONE`。脚本会等 `V27_TRAIN_DONE rc=0` 并检查 ckpt 存在（`FATAL: no ckpt` 仅当训练 rc=0 但文件不存在时触发）；V27 训练日志路径 `/root/_dl/train_v27_arith_logic.log`，pipeline 日志 `/root/_dl/pipeline_v27.log`，与任务描述一致。
- `ckpt_a3/latest.pt` 是 12-16 17:54 的 18.16GB raw base，未变；V24/V25 从它起（日志 arch/参数一致）；V27 也用它。`ckpt_sft_v102_full.pt` 是 SFT-10.2，仅供 weight_diff 对照。
- V27 mixer 的 `--extra-eval` 含 probes_v26 + suite，比 V25 的 screen 更严（V25 summary 只含到 arith_holdout_200，没有 probes_v26/suite/probes_v25）；V27 已把 `(37+4)×8` 等 10 条归一化碰撞/重复从 domain 丢掉，这是改进。
- 训练器 `meta` 不记录 seed/数据文件（§5.3）；`--save-every` 的 snapshot 也是 model-only；LoRA 的 `meta` 较完整。建议未来统一。

---

## 8. 放行结论、必修与建议

### 8.1 放行结论
**可以放行 V27（Go）。** 现有代码与数据在“token-position 配比”设计下没有阻塞性硬 bug：
- loss mask 正确（prompt 全 -100，answer+EOS 监督，移位正确，CPU 单测通过）；
- packing block-diagonal mask 正确，无跨文档注意/无跨文档 target（CPU 单测逐元素验证；V27 数据无截断边界）；
- tokenizer/EOS 正确（id1=`<|eos|>`，vocab 65,536 与模型一致，两边均直接 encode、无 BOS/chat template）；
- V27 drop/去重与 18 个 eval 文件筛选已执行，输出无 exact 泄漏；配比按 80% positions 精确达成（79.997%），各源误差 ≤64 token；
- seed 1337 + no-replacement + 无 `--mix` 的数据顺序可复现；V27 不会自动起跑。

**放行的两个“必须知悉/披露”口径**：
1. 80% 是 token-position 份额，不是 answer-token 份额；后者 domain=73.57%、logic=19.73%（logic 的位置份额 33.72% 不等于 loss 份额）。若实验目的表述为“80% 训练信号”，实际未达；若表述为“80% token”，成立。
2. 训练 prompt 93.1% 是裸题，评测 100% 带 `问：…\n答：`（V24–V27 共有）；V27 与 V24/V25 可比，但相对 raw base/理想格式的绝对能力可能被低估/偏移，评测结论需带此限定。

### 8.2 必修（建议启动前完成；均为防护/记录，不改变 V27 数值）
- **M1（运维，启动前，5 分钟）**：修 `_pipeline_v27.sh` 的等待逻辑，识别 `V27_TRAIN_DONE rc!=0` 并 fail-fast；`_train_v27.sh` 加 trap，保证被 kill/异常也写 marker（否则 pipeline 永久空转，没人知道训练失败）。
- **M2（运维，启动前）**：`_train_v27.sh` 加 `--save-every 1000`（或 500）；否则只在最后存一次 ckpt、无 resume。V26 首次启动 2 秒即 rc=1 是现实风险。若不加，Lead 需明确接受“失败=从头再来”。
- **M3（实验结论，V27 评测前/报告时）**：必须同时报告 positions 与 answer-token 两种份额（至少 §4 表），并在结论中注明 §3 的 prompt 模板差异；建议（强烈）在 V26 结束后用现有 V24/V25 ckpt 做 bare-vs-wrapped 对照（不改训练），否则 V27 的 eval 增益无法干净归因于数据配比。

### 8.3 建议（不阻塞放行）
- **R1**：若 V27 结果偏弱，先跑 2 epoch（3800 步，积分 LR≈1.75e-3，接近 V25）再判断配比，不要直接判“配比无效”；当前 V27 的总优化预算只有 V25 的 55.6%。
- **R2**：`answer-token` 口径的配比若要真正达到“两科 80% / logic 33.7%”，需把 logic 的域内 positions 提到约 64.5%（总 positions 约 51.6%，≈3.96M），当前可用 logic 仅 2.72M，做不到；要么扩充 logic 数据，要么把实验表述改为“positions 80%”。
- **R3**：logic_train 的 prompt 说“只输出…”而 answer 100% 带解释+`答案：X。`——后续要么改 prompt 要求“给出推理和答案”，要么做纯答案/CoT 的 A/B；同时抽查 30k 选择题正确性（本轮只抽检了 5 条数列）。
- **R4**：eval screen 的 near 检查对短 prompt（归一化后 <15 字符）直接跳过；建议去掉这个 early return 或改用字符 n-gram overlap + 更低的 containment 阈值，至少把 `57×64`/`63×89` 这类同算式题拦掉；同时保留 `eval_exact` 的碰撞提示（`(37+4)×8` vs `37×48`），去重/筛选用“题面+答案”双条件避免误杀。
- **R5**：评测时同时报 bare prompt 分数，至少对 arith_holdout + probes_v26 的 arith/logic 子集；这样 V27 与 V24/V25 的对比不受单一模板影响。
- **R6**：训练器加梯度裁剪（如 `clip_grad_norm_(1.0)`）与 NaN/Inf 监控（当前无），以及把 seed/batch/warmup/pack/no_replacement/数据 sha256 写入 meta；`meta` 不记录 seed 会降低复现性。
- **R7**：V27 训练后核对日志第一屏：应为 `可用样本 93,836 / 93,844`，`实际答案 token 份额 … logic_train 19.7% · arith_vertical_v2 16.2% · gsm8k_train 12.9% · arith_mul 4.9% · replay_v5_replay 4.8% · arith_add 4.7% · arith_sub 4.6% · arith_div 3.4%`（tag 级；arith_25k 被拆分）；末行应为 `已存 /root/autodl-tmp/experts_v23/reasoning_v27_arith_logic.pt（约 6.05 GB）`，随后 pipeline_v27 才会进入评测。
- **R8**（记录）：V26 的 probes_v26 也含同样 2 道 arith 同算式 + 3 条 logic 同答案（来自 V25 的 V26 混料），因此 V26 的 probes_v26 与 V27 的 probes_v26 都被这 5/600 轻度污染；V25 另有 1 条 ar-11 归一化碰撞（非真泄漏）。解读 V26/V27 的 probes 增益时把这 5 题（约 0.8%）计入噪声。

---

## 9. 证据索引 / 复现方式

- 训练器与单测：`ops/train/_sft_from_ckpt_051.py`（L184-281 make_batches，L346-385 训练/存盘；部署版 sha256 `8b452ef314a102ee86b4379335e62e8a78943035358258c3e91ff7f84b5d3be9`）；`ops/train/_sft_lora_attn.py`（sha256 同文件；L256-353 make_batches，L439-512 训练/保存/meta）；本地 CPU 测试 `.cache/new_expert_work/_test_make_batches.py*`（运行结果：`ALL CPU LOGIC TESTS PASSED`，全程无 GPU/模型加载）。
- 混料器：`ops/sft/_build_expert_mix_v23.py`（arith_logic 源 L83-90，shares L109-112，replay L133-136，EvalScreen L201-240，_tlen L243-246，预算/去重 L398-477，replay L479-546，summary L556-588）。
- 评测 prompt：`ops/eval/_eval_expert_suite.py:168`、`_eval_arith_holdout.py:64`、`_board610_run.py:69`、`_eval610.py:104-131/165`。
- 数据/份额：`/root/autodl-tmp/quality_new_experts/reasoning_v27_arith_logic_mix.jsonl`（93,844 行；sha256 `f9aa2cbd…`）+ `.summary.json`；V25/V24 同名 summary；独立复算 `/root/_audit/audit_mixes_result.json`（V24/V25/V27 的 rows/tokens/duplicates/leaks；`summary_compare.n_mismatches=0`）；本审计派生表 `.cache/new_expert_work/_token_tables.json` / `_remote/v27_tags.txt` / `_remote/prompt_audit.txt` / `_remote/final_state.txt`。
- 泄漏复核：`/root/_audit/audit_logic_mix_hits.json`（v27 的 15 hits 与 agg）、`audit_logic_mix_scan.json`、`check_collision_result.json`；本地复算 `_recheck_logic_full.py`（全量 40,000 logic：exact 0，9 个 logic probe near@0.7，其中 3 个同答案）；`_remote/v27_hits.txt`（逐项命中与答案核对）。
- 日志：`/root/_dl/train_v24_frombase.log`（137,239→137,163 可用；5000 步；top8 answer 份额）、`train_v25_frombase.log`（86,357→86,340；3300 步；top8）、`train_v26_frombase_lora.log`（09:25:59 起；MLP/LoRA 计数；09:57:19 step 2000）、`pipeline_v25.log`（V25 权重 diff：mlp rel_l2 0.003169、attn 0.004241、embed 0.017025；V25 arith 34/198）、`pipeline_v26.log`（07:18 start → 09:08 V26 rc=1/FATAL → 09:25 restart）、`pipeline_v27.log`（仅 start）；`/root/_dl/train_v23c_lora_attn.log`（43,927 行、1500 步、2e-6、MLP rel-L2 0.242%）。
- 权重 diff：`/root/autodl-tmp/eval/v24_frombase_weight_diff_vs_raw.json`、`v25_frombase_weight_diff_vs_raw.json`；V23c `v23c_lora_attn_weight_diff.json`。
- 评测分数（V24/V25/23c/v102）：`/root/autodl-tmp/eval/v24_frombase_arith_holdout.json` 35/198=17.7%、`v25…` 34/198=17.2%、`v23c…` 40/198=20.2%、`v102…rescored` 27/198=13.6%；suite 26/76=34.2%、25/76=32.9%、24/76=31.6%、v102 25/76=32.9%。
- 002 状态快照：09:58:37 CST；V26 09:57:19 step 2000/3300；V27 无训练进程/无输出 ckpt/无 train_v27 日志；`_pipeline_v27.sh` 仅等待；`V26_DONE` 计数 0；无 crontab/at/tmux/screen；`ckpt_a3/latest.pt` 12-16 18.16GB 未变；输出目录磁盘 `/root/autodl-tmp` 剩 128G、`/` 剩 6.8G。
