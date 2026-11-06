# ops/diag — 一次性诊断脚本索引

> 这里放的是**为了回答某个具体问题而写的一次性脚本**：采样器重放、掩码审计、语料抽检、
> 重启闸门、复读体检等。它们不是训练流水线的一部分，但**每一条都有对应的文档结论**，
> 所以必须入库，否则「文档里的数字无法复跑」。
>
> ⚠️ 这些脚本里写的是 **002 上的绝对路径**（`/root/repo`、`/root/v21`、`/root/autodl-tmp`），
> 只能在那台机器上跑。本地仓库里保留它们是为了**可审计**，不是为了本地执行。
>
> ⚠️ **凭据红线**：本目录不允许出现任何密码 / 跳板机地址 / paramiko 凭据。
> 提交前跑 `ops/tools/_check_secrets.sh`。

## 一、采样器 / 数据流

| 脚本 | 回答什么问题 | 对应文档 |
|---|---|---|
| `_replay_sampler.py` | 重放 rank0 采样器，得到「每一步读哪个 profile/分片」 | `docs/每桶loss实测_20261106.md` |
| `_align_loss.py` | 把重放结果与 `log.jsonl` 逐点对齐 | 同上 |
| `_report_segments.py` | 按 buffer 分段出 loss 表（段内/段间方差） | 同上 |
| `_doc_continuity.py` | 相邻 step 是否同一篇？有没有被读两遍？ | `docs/文档连续性与loss抖动_20261106.md` |
| `_same_step.py` / `_same_step2.py` | profile 固定效应 + log(step) 趋势，把不同 profile 折算到同一步 | `docs/每桶loss实测_20261106.md` §9 |
| `_which_profile.py` | 某个 step 当时在读哪个 profile（复读指标的关键混淆因素） | `docs/复读率监控方案_20261106.md` §13 |
| `_bucket_loss_recent.py` | 只看 v14.17 生效后（step≥25000）的按 profile loss 趋势 | `docs/掩码审计_20261106.md` |
| `_epoch_audit.py` / `_epoch_audit2.py` | 18 桶轮数审计（v1 算错过，v2 是修正版） | `docs/轮数审计_20261106.md` |
| `_check_newshard.py` | 换数据后采样器是否真读到新分片 | `docs/重启记录_20261106_v1417.md` |
| `_test_fastforward.py` | 采样器快进的耗时与确定性 | 同上 §四 |
| `_test_prefetch_tag.py` | 预取队列是否把 (profile, bucket) 与 batch 一起送出 | 同上 §二 |

## 二、掩码

| 脚本 | 回答什么问题 |
|---|---|
| `_mask_blackhole.py` | 哪些 profile 根本没有掩码目录（全量注入） |
| `_profile_epochs.py` | 桶内单个 profile 的真实轮数（桶级会掩盖桶内差异） |
| `_mask_align.py` | 掩码长度到底对应「全部分片篇数之和」还是「单片篇数」 |
| `_verify_maskpatch.py` | 全局篇偏移补丁是否与离线期望一致（6 个 profile 抽检） |
| `_stale_weights.py` | 权重表的 `masked_tokens` 是否过期 |
| `_stage_weights.py` | 用实测可用量生成待生效权重表 |
| `_gen_v1417.py` | 生成 v14.17 权重表并预览桶内轮数变化 |
| `_zero_weight_check.py` | 权重为 0 但盘上有数据的 profile（1e-9 饿死） |

## 三、语料抽检

| 脚本 | 回答什么问题 |
|---|---|
| `_clean_qa_v2.py` | qa_v2 元数据剥离（三种转储格式） |
| `_verify_clean.py` | 清洗后按验收线复验（URL / 元数据块 / JSON 键值） |
| `_qa_meta_audit.py` | 对话/推理桶的元数据与特殊标记占比 |
| `_qa_token_share.py` | 把脏内容从「字符占比」换算到「token 占比」 |
| `_code_compare.py` | code_sc vs dl_code 的体裁对照 |
| `_code_noncode.py` | 代码桶里「非源码内容」（i18n 字典 / JSON 转储）占比 |
| `_diag_qa_raw.py` | 直接看原文 repr，确定字段名与转义层数（不要猜） |
| `_mdmath_audit.py` | md_math 被掩码剔除的篇是垃圾还是误杀 |
| `_verify_template.py` | 语料的「模板密度」复核 + 行级去重规则的杀伤面 |
| `_show_dupblocks.py` | 高重复行的代码块到底长什么样（决定性证据） |
| `_verify_crossclaim.py` | 核对「硬循环率」「loss 抖动」「梯度范数是否记录」 |

## 四、存档 / 归档

| 脚本 | 用途 |
|---|---|
| `_archiver_once.py` | 六个归档点的手动触发器（容器内无 cron） |
| `_extract_model.py` | 从 18 GB ckpt 抽出 6 GB model-only（含 `--strip`） |
| `_test_guard.py` | 归档磁盘守卫 + 前缀剥离 + 键名冲突的单测 |

## 五、重启闸门与运维

| 脚本 | 用途 |
|---|---|
| `_preflight_gate.py` | **总闸门 A–G 八段**：代码配置 / 阶段配比 / 数据 / qa_v2 / 权重表 / 存档 / 环境 / 已知未修 |
| `_restart_precheck.sh` | 停机前的只读快照（不改任何东西） |
| `_apply_v1417.sh` | 权重表 + config 版本号落位 |
| `_do_swap.sh` | 停机 → 替换 qa_v2 → 复检（复检失败就不启动） |
| `_final_restart.sh` | 停机 → 闸门 → 启动 一条龙 |
| `_relaunch.sh` | 续训启动（`SAMPLER_FF=1` 快进，不重放） |
| `_watcher.py` | 93% stable 存档 watcher |
| `_start_monitor.sh` / `_restart_monitor.sh` | 复读监控的幂等启动（按 pidfile，不用 `pkill -f`） |
| `_fix_config.py` / `_check_cfg002.py` | 修 YAML 两行标量踩坏的那次；校验 002 的 config |
| `_post_apply_check.py` | 落位后的 22 项自检 |
| `_prove_ckpt.py` | 证明 ckpt 里有 Adam 状态（「重启≠从头训练」的证据） |
| `_pack_diag.sh` | 本目录的打包器（按清单，不碰历史脚本） |

## 六、复读体检

| 脚本 | 用途 |
|---|---|
| `_rep_check.py` | **数据侧**复读：token 流的 rep2/3/4、最长周期、坏窗占比 |
| `_rep_check.py` 的模型侧兄弟 | `ops/eval/rep_check.py`（30 题固定题库，5 指标 + 跨样本重叠） |
| `_rebuild_trend.py` | 从 `pct_*.json` 重建趋势表（带 profile 列） |

## 七、不在本目录、也不该入库的东西

`002:/root/` 下还有 **700+ 个历史一次性脚本**（`_q30.sh`、`_dlmm4.py` 之类），
它们是过去几周各轮实验的残留，其中 **13 个含凭据**（`_auth.sh`、`_push003.sh`、`_a19.sh` …）。
**一律不入库**，理由：

1. 大部分已经跑完、指向已删除的路径，进库只会增加"看起来能用其实不能用"的假象；
2. 含跳板机密码，进 git 就是永久泄漏（即使后来删掉，历史里也在）；
3. 真正有价值的结论已经写进 `docs/`，需要复跑时按 §一~§六 的脚本即可。

若将来确实需要某个历史脚本，用 `_pack_diag.sh` 的清单机制**逐个加入并过凭据扫描**。
