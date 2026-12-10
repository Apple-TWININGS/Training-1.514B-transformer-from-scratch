# Laniakea-1.5B · 评审包（2026-12-10）

本包是给评审/评委的最小可用快照：**代码 + README + 评测（小模型榜 / 总榜）**。
不含权重与大语料（权重在冷备与 E 盘，见下）。

## 一句话结论

自研 1.5B（从零预训练 → 代码 CPT → SFT）在统一语义口径 610 题上拿到 **313–338 分**，
稳定超过同尺寸开源模型（R1-1.5B 277、Hunyuan-0.5B 251、Llama-3.2-1B 242）；
2B 底座 + 我们的 SFT 配方（Puro-2B-OSS-SFT）达到 **444**，证明配方不弱，底座规模仍是主变量。

## 榜单

| 文件 | 内容 |
|---|---|
| `docs/bench/board610_small.png` | 小模型榜（≤2B，15 行）：外部紫、自研红 |
| `docs/bench/board610_small_nohallu.png` | 同上，去掉无区分度的"抗幻觉"维，按 596 题重算 |
| `docs/bench/board_merged.png` | 总榜（37 行，含 9 家商业 API 锚点） |
| `docs/bench/board610_small.{html,xlsx}` / `board_merged.{html,xlsx}` | 可交互 / 可编辑版本 |

## 我们的臂（610 语义）

| 臂 | 语义 | 说明 |
|---|---:|---|
| Puro-2B-OSS-SFT | **444** | 清华 Puro-2B base + 我们的 295 SFT 配方（红=我方产物） |
| OSS-1.5B-ctV3 | **338** | 代码 CPT 基座 + V3 配方（当前 1.5B 自研最好） |
| OSS-1.5B-V3 | 313 | 205k 基座 + V3 配方 |
| V7 / V4 | 305 / 303 | 工具/计算强化、计算强化 |
| Legal304 / 295 | 293 / 289 | 法务专项、295 聊天修复基线 |

## 判据与复现（关键：三把尺子不混用）

1. **规则尺** `dist/judge_v5/judge.py`（v5.6+patch, 0/1）
2. **语义尺**：规则失败题交 `deepseek-chat` 重判（`sem606.py` 系列脚本）
3. **代码执行尺**：`ops/bench/_judge610_codeexec.py` + `docs/bench/code_tests.json`（抽代码 → 跑 assert）

复现一条评分的命令：

```bash
python ops/eval/_board610_run.py --ckpt <ckpt.pt> --out answers.jsonl
python .cache/ovl/sem610.py answers.jsonl myarm        # 规则 + 语义
python ops/bench/_judge610_codeexec.py --answers answers.jsonl:myarm --out code.json
```

## 已知局限（主动说明）

- **代码维是短板**：25 道代码题在严格执行下自研臂 3–5/25，主因是模型倾向输出散文/伪代码而非可执行 `def`；
  老账本里的"代码 22/25"是旧关键词判据残留，用现行执行判据重判老臂只有 7–9/25。
- **抗幻觉维无区分度**（全场 0–7/14），建议看 `_nohallu` 版本。
- 部分外部行为 legacy 口径（Puro、MiniCPM5 等来自 11 月账本），已在榜内注明 `†`。
- 代码 F1/学习曲线等更多细节见 `docs/sft/V8-数据修正清单-20261209.md`。

## 仓库与权重

- 主仓库：`https://github.com/Apple-TWININGS/Training-1.514B-transformer-from-scratch`
- 权重冷备：`cold:/root/autodl-tmp/from051_arms_20261210/`（V3/V4/V7/ctV3，含 md5）
- 本机备份：`E:\checkpoint\{sft_v3_latest.pt, sft_ct_v3.pt}`
- 完整历史 README：`docs/_archive-README-20261204.md`

## 包内结构

```
README.md / README.zh.md / SUMMARY.md     # 说明与一页纸
config/                                   # 模型与训练配置
model/                                    # 模型实现（现代 decoder、paged attention）
train/                                    # CPT / SFT / 采样器 关键脚本
eval/                                     # 610 跑测、代码执行、判据
bench/                                    # 榜单生成与执行测试
serve/                                    # OpenAI 兼容本地对话页
docs/bench/                               # 两张榜（PNG/HTML/XLSX）
docs/sft/                                 # SFT 账本与 V8 数据修正清单
```
