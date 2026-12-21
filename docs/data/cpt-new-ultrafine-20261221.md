# cpt_new 旧候选 ultrafine_clean / ladder_10b 停止与排除记录（2026-12-21）

> 执行人：audit-knowledge；机器：002。用户最新指示：**只加新料；`ultrafine_clean` 不要，不清洗、不纳入最终新料；`ladder_10b` 也停止（可能是旧/已用）**。
> 本文件记录停止前已做的只读复核与排除结论；**没有为 ultrafine 或 ladder 产出任何 bin / manifest，也没有创建 `cpt_new/ultrafine/`**。新推理/数学源的产物与报告见 `docs/data/cpt-new-reasoning-20261221.md`。
> 未训练、未 commit、未修改任何源目录；只读采样/审计临时文件在 002 `/root/autodl-tmp/_new_ultrafine_audit/`。

## 1. `corpus-v23/ultrafine_clean` — 用户排除 + 本身不是未入训新料

- 源：`/root/autodl-tmp/corpus-v23/ultrafine_clean`，259 个 `.bin`，**2,103,382,034 B = 1,051,691,017 token**（uint16），**源文件无 EOS**；按每文件 2048-token 对齐得到 **513,521 个 windows / 2048-token 文档**；`_summary.json`：kept_tokens 1,051,691,017 / kept_docs 513,521；另有 `ultrafine_clean_eos`、`ultrafine_clean_packed` 各 300M token 的 2048-window 打包，不是额外新内容。
- 审计抽样（300 篇 2048-token 全文 + 300 随机片段；固定种子 2026122110/2026122120；`_new_ultrafine_audit/samples_ultrafine.jsonl` 与 `audit_summary.json`）：
  - **农技/畜牧/林业/水产**广泛存在：`AGRI` 正则命中文档 **183/300=61.0%**（样本如大樱桃种植、猪场/免疫、水产养殖、森林抚育等）；实际抽查中 `农业/农民/农村/种植/养殖/蔬菜/饲料` 高频。
  - **医疗/健康/中医养生占绝对主体**：`MED` 命中 **281/300=93.7%**；样本含中医“冬病夏治”、癌/糖尿病/乙肝/HPV/药品说明书、生殖/孕产等内容（不是普通常识知识）。
  - 脏/模板/广告：`SEO` 宽规则 doc 133/300=44.3%（其中“推广/注册”等大量为正文普通词，真实 SEO 页较少）；`AD` 35/300=11.7%（微信号/公众号/引流/捕鱼/棋牌等）；`TMPL` 200/300（“首先/最后/其次”为主，并非全是 AI 模板）；`garbage`（FFFD/PUA/ctrl）8/300=2.7%；`PII` 1/300；`rep_any` 2/300。
  - 片段统计（300）：FFFD/垃圾较少；token 长度因窗口截断变短（均值 988，min 1）；SEO/AGRI/AD 命中相应下降。
  - 内容格式：2048-token 窗口，绝大多数文段从句子中间开始/结束（`ends_punct` 仅 10/300）；无 EOS，需按窗重建。
- **“是否真的未入训”复核：不是“未入训”，是旧 `ultrafine_zh` 的再过滤版**：
  - `corpus-v23/ultrafine_clean` 由旧 `/root/autodl-tmp/corpus-v22/ultrafine_zh`（9 个 `.bin`，2.0G，**1,061,945,662 token、518,525 个 2048-window、无 EOS**）过滤掉 10.2M token 得到；`/root/_filter_ultra.log` 记录 9 个 `uf0_00X_clean.bin` → 保留 1,051.7M token / 513,521 docs。
  - `corpus-v21/ultrafine_zh` 的 9 个 bin 是直接 **symlink → `corpus-v22/ultrafine_zh/uf0_00X_clean.bin`**。
  - 旧 `ultrafine_zh` 已在 **36B run**（v21/v22）的 `ultrafine_zh` 桶被消费：`docs/train/36B-配方与审计-20261115.md` 配额 **ultrafine_zh 0.89B**，池 1.062B → **≈0.84 遍**（并见 `docs/data/配比表-20261111.md` “ultrafine_zh 0.89B”）。
  - 指纹：候选 300 篇的 **128-token 前缀 300/300 都能在旧 `ultrafine_zh` 原始 token 流里按字节精确找到**（`remote_uf_containment.py`，`bytes.find`）；仅 6/300 恰好整 2048-window hash 相同（旧→候选重新过滤/切窗导致 window 边界移位），说明是**同内容清洗重打包**，不是新 raw。
  - 其它 run：v6b/v6c 的 manifest 虽把 ultrafine_clean 放进 replay_zh，但 `_restart_v6b.log`/`_restart_v6c.log`/`_restart_v6d.log` 只有 wait 行；实际 `_v2_full2.log` 的 `V2Sampler` 只有 `corpus-v2-full-v3`（169,510–171,000）与 `corpus-v2-full-v6e`（171,010–172,550）；`v6e` manifest 不含 ultrafine_clean。v7 preflight 明确因“农技样本”排除 ultrafine_clean，之后 v7–v8i17 / fixed2 / fixed6 / V17 也不含它。**但 36B 已吃过同一批旧 `ultrafine_zh`**，因此不能当新料。
- **结论：按用户明确要求排除（不清洗、不产 bin、不计入 2.5B 新料）**。即便用户没排除，它也属于“内容已由 36B `ultrafine_zh` 消耗的旧料重打包”，不是“没吃过的新料”。

## 2. `ladder_10b/part-000.bin` — 已用同源 CWT 旧料，停止并剔除

- 源：`/root/autodl-tmp/ladder_10b/part-000.bin` 一个 bin，**599,802,388 B = 299,901,194 token / 793,730 篇**（均值 376.8、中位 282、min 70、max 11,289；EOS 正常、末尾 EOS、0 空）；无 manifest。
- 来源：`/root/clean_10b.py` 的 `OUT=/root/autodl-tmp/ladder_10b`，输入按序为 `cwt2_hq/*.parquet`（ChineseWebText2.0-HQ）+ `opencsg_v2/*.parquet`（OpenCSG chinese-fineweb-edu-v2）；`_clean_10b.log` 显示 11 个 cwt 文件、1.1M 行、291.6M token 后进程停止（2026-11-30 20:44–20:47 写出 part-000）；这是新 10B（CWT2.0-HQ+OpenCSG v2）在 002 的**中断首片**。
- 与已用 `ladder_10b_final` / fixed2 关系：
  - `ladder_10b_final`（010 上 20×500M +4 空，约 19G，已由 002 在 12/16 清理删除）是 v7/v8 的 `new_zh`：v7/v8 manifest 显示 `ladder_10b_final` 10.0B 池、权重 **7.08–7.13B（≈0.71 遍）**；v8h/v8i 改为 `v8h_new_zh_ladder` 4.6B，v8i2 起改为 `v8i2_zh_clean` **4.511B**（fixed2 `new_zh` 46 片；v8i2–v8i17 主训与 fixed6 `new_zh` 使用），均为同一 CWT/OpenCSG new-10B 的过滤版本。
  - 抽样 300 篇与 fixed2 `new_zh` 全量 hash（10,464,370 篇 / 4,500,915,389 正文 token）比对：**full 240/300=80.0%**，p13 243/300=81.0%，p64/p128 240=80.0%；token 加权样本重叠 **77.89%**（87,844 / 112,775 token）——大比例整篇已用。
  - 未匹配 60/300：多为正常新闻/文章（少量 <200 token：11/60；<500：46/60；3 SEO、3 广告、3 法律词、12 模板词、0 garbage、0 rep）；但 **`ladder_10b_final` 已从 002 删除，无法对 raw v7/v8 10B 做 hash 确认这 20% 在 raw `new_zh` 未用过**；它们很可能在 v7/v8 raw 10B 阶段被采样，或是在生成 v8h/v8i2 clean 时被过滤掉的较短/低质文档。不能当作“已确认未用的干净新料”。
  - 与 V17 `cpt_v17_mix` 全部 6 profiles 全文 hash：**0/300**；与旧 `ultrafine_zh`：0/300（不相关）。
- **结论：按用户指示停止 ladder，不产 bin、不计入新料预算**。该 20% 残差（≤约 60M raw token；更可能只有几十 M）也不足以支撑 0.5–1.0B 目标；若后续要 CWT 新料，应使用**未入训的原始 CWT/OpenCSG 新分片**做从头审计，而不是 ladder_10b 残片。

## 3. 产物/预算影响

- `cpt_new/ultrafine/`：**未创建**；没有 ultrafine/ladder 输出 bin。
- 本轮（2026-12-21 新料线）实际新料贡献见 `docs/data/cpt-new-reasoning-20261221.md`：`cpt_new/reasoning/` **62,824 篇 / 698,766,337 正文 token / 698,829,161 含 EOS**，8 片，占 2.5B 新料预算约 **28.0%**；其余需从其他新源补足。
- 本地审计脚本/证据在 `.cache/cpt-new-ultrafine/`（`remote_sample_new.py`、`remote_uf_inspect.py`、`remote_uf_containment.py`、`remote_compare_new.py`、`remote_ladder_residual.py`、`remote_ladder_tokens.py` 等）与 `.cache/cpt-new-reasoning/`（本报告所需输出统计）；002 只读审计临时目录 `/root/autodl-tmp/_new_ultrafine_audit/`。

*记录完成：2026-12-21（Asia/Bangkok）。*
