# 交接文档：Laniakea-1.5B（2026-11-21 第一版）

> 用途：任何人接手这个项目，看这一页就能继续跑。
> 维护：每周更新一次；有重大变化（新模型、新评测口径）当天更新。
> 项目与个人工具的边界：仓库、文档、权重、脚本属于项目；本机上的 DSH/Agent 属于个人，不随项目交接。

## 1. 一句话状态

从零训练的 1.5B 中/英/印尼三语模型（代号 **Laniakea**，对外称 **OSS 自研模型**）。
预训练预算 **36B token**，当前 **28.5B（79.2%）**；SFT 最强版本 **soft_v5 / v4：610 题 209/610（34.3%）**。

| 指标 | 最新值 | 时间 |
|---|---|---|
| 预训练 step | 145,000 / 183,105（**79.2%**）| 2026-11-22 06:00 |
| 93% 退火点 | step **170,288**（约 2.6 天后进入 decay 配比）| — |
| 训练 loss（桶加权）| 约 2.1（近期窗口）| — |
| val loss（819,200 token 协议）| **2.675**（step 129k）| 2026-11-20 |
| 吞吐 | 21.5k tok/s（单卡 A800，2 进程 DDP）| — |
| 610 最强 | v4 / soft_v5 **209/610**（v7b 197；v6d 198）| 2026-11-19 |
| 1009 新卷 | Qwen2.5-1.5B 33.9% · **v4 15.3%** · v6d 16.7% · **v4plus 14.3%**（78% 基座 + v4 配方，没回到 v4）| 2026-11-22 |
| 英文 150 | v4 57.3% / v6d 55.3% / 基座 50.0% / soft_v5 44.7% | 2026-11-20 |

## 2. 资产在哪

| 资产 | 位置 | 备注 |
|---|---|---|
| 代码/文档/评测 | `github.com/Apple-TWININGS/Training-1.17B-transformer-from-scratch` | 主仓，main 分支 |
| 预训练权重 | 002: `/root/autodl-tmp/ckpt_31b_v2/latest.pt`（18GB）| 每 500 步覆盖 |
| SFT 权重 | 021: `/root/autodl-tmp/ckpt1p5/*.pt` | soft_v5 / v4 / v6d / base_75 |
| 本地权重归档 | `E:\checkpoints\`（80GB 可用）| 已清理，仅留各尺度最优 1–2 个 |
| 删除台账 | `docs/train/deleted_ckpts_20261121.json` | 删了哪些、多大 |
| 演示前端 | `C:\鲸鱼\deepseek-web`（自有 git 仓）+ 仓库镜像 `web/demo-chat/` | 28 文件，可独立启动 |
| 评测题集 | `docs/bench/bench610.json`、`bench_en_150.json` | 判据 v5.6 |
| 榜单 | `docs/bench/board610.json` + png/xlsx/html | 固定格式：我们 2 + 阿里 3 + 其他外部 |

## 3. 机器与账号

| 机器 | 用途 | 接入 |
|---|---|---|
| 002 | 预训练（A800 80G，436GB 盘）| `ssh -i <key> -p 20639 root@connect.nma1.seetacloud.com` |
| 021 | SFT / 评测 / 导出（A800 80G，172GB 盘）| `ssh -p 13597 root@connect.nma1.seetacloud.com` |
| 051 | 备用（已关机）| — |

> ⚠️ 机器密码/私钥不进仓库，交接时线下转交。

## 4. 复现路径（三条命令）

```bash
# ① 预训练续训（002）
bash /root/repo/ops/train/_relaunch_v3.sh    # 参数写全，勿用 _relaunch_v2.sh（漏 --lr/--accum/--tokens）

# ② SFT（021）
python ops/train/_sft_from_ckpt_051.py --init <base.pt> --sft <data.jsonl> \
  --out <out.pt> --steps 38000 --batch 8 --seq 1024 --lr 1.5e-6 --save-every 9500

# ③ 评测（021）
python ops/eval/_eval610_hf.py --ckpt <out.pt> --suite 610 --out-dir <dir>
python ops/eval/_eval_en.py  --ckpt <out.pt> --out <dir>/en150.json
```

数据构建：`ops/sft/_build_v7.py`（v7/v8 共用，`--en-rep` 控制英文上采样）。

## 5. 已知坑（都是踩过的）

| 坑 | 现象 | 处理 |
|---|---|---|
| val 与训练抢显存 | CUDA OOM（11-18 曾停摆两天）| val 放到 021 跑，别在 002 上跑 |
| `_relaunch_v2.sh` 漏参数 | lr 变 3e-4、accum 1，训练等于废掉 | 用 `_relaunch_v3.sh` |
| 判据口径混用 | 同一批答案 131 vs 168 | 只引 `board610.json` 里的数（v5.6）|
| 统计跨重启边界 | bucket loss 出现假上升（wiki +0.35）| 按 step 去重，只用当前 run 窗口 |
| 品牌词进 SFT 数据 | 模型自己蹦出竞品名 | 入库脚本统一脱敏替换 |
| seq 1024 担心截断 | 实测 p95=772、仅 2.2% 超 1024 | 保持 1024 即可 |
| 0.6→1.0 这类写法 | 被误读成“两段” | 写单值，阶段只有 base/mid/decay |

## 6. 下一步（按优先级）

| 事项 | 状态 | 说明 |
|---|---|---|
| 75% 基座 → SFT v7b | **进行中**（lr 3e-6，从 50% 检查点分支）| 17:30 出分 |
| 93% 快照（170,288）| 约 3.3 天后 | 出生即启动 lr 线性退火 |
| 8K 长上下文 | 方案已定 | `docs/train/长上下文-8K-方案-20261120.md` |
| v8（英文 6.3%）| 数据已建 | `--en-rep`，Dolly QA 1,650 条 |
| GRPO / RFT | 方案已写 | `docs/sft/GRPO方案-R1式-20261119.md` |

## 7. 口径纪律（对外汇报必须遵守）

- 说 **36B 预算、已训 27B**，不说“24B”
- 说 **209/610（34.3%）**，同时说明低于同尺寸公开模型（Hunyuan 36.7%、MiniCPM4 48.7%），原因是**预训练预算差 3 个数量级**
- 英文弱（55.3%）要主动讲，不回避
- 所有分数注明判据版本（v5.6）

## 8. 联系人

| 角色 | 说明 |
|---|---|
| 项目发起人 | （交接时填写）|
| 训练/评测负责人 | （交接时填写）|
| 演示环境负责人 | （交接时填写）|
