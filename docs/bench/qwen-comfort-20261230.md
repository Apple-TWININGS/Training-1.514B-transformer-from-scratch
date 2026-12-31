# Qwen2.5-1.5B-Instruct + 5 LoRA / 6-expert router（2026-12-30）

**一句话**：在 **Qwen2.5-1.5B-Instruct 外部基座**（18T token 预训练，不是我们自训的 1.5B）上训练 5 个 LoRA 专家（e1 数学、e2 陈深人格/故事、e3 AI→人喜剧、e4 翻译、e5 代码工具），用请求级规则 router 在 610-v3 上正式评测：**base 404/610（66.2%），router 419/610（68.7%），router 净 +15**。两份答卷均 0 空输出。

> 口径：610-v3 = 285 `v3` + 125 `tool` + 200 `supp`（general140_v25），judge `v5.6+patch+key1123b`，greedy、Qwen2.5-Instruct chat template、题面 `max_tok`。**不是** 610-v1。
> 历史参考：Qwen2.5-1.5B-Instruct 在 610-v1 上是 rule 396 / semantic 483 / scope A 430；**430 是 v1 的 scope A，不能和 419（v3 rule）直接比**。

## 5 个 LoRA（全部训练完成 2026-12-30 22:09:27）

| 专家 | 数据 | 训练 | adapters |
|---|---|---|---|
| e1 数学 | 12k 行 | 2000 步 | `adapters/e1_math` |
| e2c 陈深人格+S16 | 1,551 可用行（原始 1,573） | 776 步 / 2 epoch，约 6.3 分钟 | `adapters/e2c_chenshen_s16` |
| e3b AI→人喜剧 | 152 行 | 4 epoch / 152 步 | `adapters/e3b_comedy_clean` |
| e4 翻译 | 9,159 可用行 | 573 步 | `adapters/e4_translation` |
| e5 代码/工具 | 8,206 可用行 | 2052 步 | `adapters/e5_code_tool` |

e2c 数据：`qwen_e2c_chenshen_s16.jsonl`（S16 人设 715 + 陈深宇宙 228 + E 122 + 通用 500 + 人物卡 8；陈深 493 行，老周 25 行）。e3b：`qwen_e3b_comedy_clean.jsonl`（AI→人喜剧 112 + 幽默 40）。两者均无半句截断。

## 610-v3 正式结果

| 模型 | 610-v3 规则 | 空输出 | 说明 |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct base（e0） | **404 (66.2%)** | 0/610 | 纯 base，5 个 adapter 加载但用 `disable_adapter()` |
| base + 5 LoRA + 请求级 router | **419 (68.7%)** | 0/610 | 命中规则路由到 e1/e2/e3/e4/e5，否则 base |

**路由分布**：base 366 / e5 工具 144 / e1 数学 77 / e4 翻译 20 / e2 陈深 3 / e3 喜剧 0。

**分维（base → router）**：
agent 64→72（+8）、code 15→18（+3）、reasoning 43→48（+5）、knowledge 80→81（+1）、translation 41→41、english 37→37、eq 9→9、fmt 24→24、halluc 7→7、safety 62→62、creative 22→20（−2）。
净 +15 主要来自 e5（工具 144 题，agent +8 / code +3）和 e1（数学 77 题，reasoning +5）；e2 只路由 3 题，creative −2。**router 确实有贡献，不是全靠 base**；但它不是 token-level MoE，也不是自训 1.5B。

## 6 专家 demo（冒烟，不是分数）

`/root/autodl-tmp/qwen_comfort/eval/qwen_moe_demo.jsonl`：e1 数学回 31（正确）、e4 翻译正确、e5 回文函数正确、base 光合作用正常。e2《陈深的第一天当人》2,128 字、e3《大模型去相亲》1,696 字；能看出陈深/夜神月/毛肚味，但**因果仍乱，不算会写完整好故事**。不要拿 demo 当 610 分数。

## 文件

- 远端答卷：`/root/autodl-tmp/eval/board/qwen_moe_router_610v3.jsonl`、`qwen_moe_base_610v3.jsonl`（score 同名 `.json`）
- 本地副本：`.cache/qwen_data/qwen_moe_router_610v3.jsonl` / `_score.json`、`qwen_moe_base_610v3.jsonl` / `_score.json`
- 评测脚本：`ops/qwen/_eval_router_610v3.py`（`--mode router|base`，与 `_board610_run.py --bench-version v3` 同题面/`max_tok`）
- 路由 demo：`ops/qwen/_route_moe.py`、`.cache/qwen_data/qwen_moe_demo.jsonl`

## 注意

- Qwen router 是 **外部基座 + 5 LoRA + 规则 router**，和自训 1.5B（45.8B token）不是同一预算/赛道；419 不能直接对比 SFT-Soup 351（610-v3）之外的跨版本数字。
- 自训线当前：610-v3 SFT-Soup **351**（v3en 354）、V45 SoupMoE **339**（v3en）。
