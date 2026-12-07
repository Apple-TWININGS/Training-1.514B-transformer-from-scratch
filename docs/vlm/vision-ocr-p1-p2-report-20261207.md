# 视觉/OCR 合同字段抽取实验报告（P1/P2，2026-12-07）

> 结论先行：**1.5B（SigLIP-so400m + 4×384 tile + projector/LoRA）做不了合同字段抽取**。
> P1 基线、P2 三轮重训（v0/v1/v2）、以及“完美 OCR 文本 + 文本模型”对照全部失败，
> 字段准确率均为 0。后续合同字段建议走 OCR + 规则/正则或 API 大模型，1.5B 只保留对话定位。

## 1. 评测集

- 来源：`.cache/contract_v2/contracts.jsonl`（40 份真实合同文本，中/印尼混合）
- 选 11 份（排除训练用 doc）渲染成 **70 页 A4**，150dpi / 1000 或 1240px 两版
- gold 字段：`parties`（甲乙方）、`amount`（金额）、`dates`（日期）、`contract_no`（合同编号）、`clauses`（条款号）
- 指标：JSON 解析率、逐字段页级命中率（gold 全部值都出现在预测里才算过）、页级字段分
- 构建脚本：`ops/vlm/_build_contract_eval.py`（1240px 版 / 1000px 版）
- 评测脚本：`ops/vlm/_doc_eval.py`（视觉，4-tile）、`ops/vlm/_doc_text_eval.py`（文本路线）

## 2. P1 基线（不重训，只换文本骨架）

| 骨架（proj 用 `projector_vsft_1126.pt` + `lora_vsft_1126.pt`） | JSON 解析率 | 字段准确率 |
|---|---:|---:|
| base100p | **0%** | 0 |
| t2r（295→teacher2→refusal） | **94.3%** | **0%**（contract_no 0/5、clauses 0/17、dates 0/5、parties 0/12） |

- base100p 只会“看图说话”，完全不按格式；
- 换 t2r 后格式跟上了（94.3% 能输出 JSON），但**字段全错**——说明 projector 没学到“读字”。

## 3. P2 重训

### v0（首次尝试）
- 数据：101,102 行长答里抽 **600 页**渲染图（1240px），答案=字段 JSON
- 训练：t2r 骨架 + projector/LoRA，**600 步，lr 2e-4 / 1e-4**
- loss：step20 7.27 → step40 0.60 → step100 0.019 → step120 0.0037 → step600 **0.0000**
- 评测：**JSON 解析 0%**，输出退化为 `{"{"{"["["[` 复读 → **过拟合/格式崩溃**

### v1（非空 gold + 低 lr + 密集 checkpoint）
- 数据：只保留 gold 非空的 **193 页**（1000px，缩小分辨率便于上传）
- 训练：**160 步，lr 5e-5 / 3e-5，10% landmark caption replay**，每 20 步存点
- loss：8.53 → 6.84 → 5.97 → 4.68 → 3.93（step 80）→ **0.74（step 160）**
- sweep（12 页）：step20 解析 25% / 字段 0；step40 8.3%；step60–160 **0% / 0**

### v2（统一分辨率 + 短训练 + replay）
- 评测集重渲染为 **1000px**（与训练一致），训练 **40 步，lr 5e-5 / 3e-5，15% replay**，每 10 步存点
- sweep（14 页）：step10 解析 **28.6%** / 字段 0；step20 21.4%；step30/40 **7.1%** / 字段 0
- **结论：统一分辨率没有解决问题**——不是缩放，是 4×384 tile 根本读不了密集合同文字

## 4. 文本路线对照（完美 OCR）

把页面 gold 文字直接喂给文本模型（t2r / 295），模拟“OCR 已经做对了”的情况：

| 提示方式 | JSON 解析率 | 字段准确率 | 现象 |
|---|---:|---:|---|
| JSON 提示 | 30–34% | 0 | 模型切成**工具调用模式**（`{"tool": "get_contract_page"...}`） |
| 行式抄录提示（甲方：/乙方：…） | **100%** | **0** | 输出空数组，或把原文整段抄回来，不抽取 |

## 5. 根因

1. **视觉编码分辨率不足**：SigLIP 384px/tile，4 tile 拼 2916 token，对 A4 密集小字仍不可读；projector 从未在 OCR 任务上监督过。
2. **1.5B 结构化指令跟随弱**：即使给完美文本，模型也不按“抽取字段”执行，倾向于复制原文或调用工具。
3. **训练数据里的工具调用偏置**：看到“合同 + JSON”就输出 `{"tool": ...}`。
4. **数据规模/多样性不足**：193–600 页 + 600 步以内无法教会“读字”，只会背 JSON 模板（loss 0、评测 0 是典型信号）。

## 6. 结论与后续

- **停止**用 1.5B vision 做合同字段抽取；视觉臂只保留“图片描述 / demo”定位。
- 合同字段抽取走 **OCR（RapidOCR/PaddleOCR）+ 规则/正则 + API 大模型**：
  - 金额/日期/编号/条款号：正则即可拿到很高准确率；
  - 甲乙方/条款语义：API 大模型（含工具调用）更稳。
- 若未来一定要端上 1.5B：需要 **更高分辨率视觉编码（doc 专用 encoder/更大 tile）** + **专门抽取数据集（>5k 页）** + **蒸馏自 API 模型**，这不是 1–2 小时能完成的。

## 7. 复现与文件

| 内容 | 路径 |
|---|---|
| 评测页构建 | `ops/vlm/_build_contract_eval.py` |
| 视觉评测 | `ops/vlm/_doc_eval.py` |
| checkpoint sweep | `ops/vlm/_doc_eval_sweep.py` |
| 训练 | `ops/vlm/_train_doc_extract.py`（v0）、`_train_doc_extract_v1.py`（v1/v2） |
| 文本路线 | `ops/vlm/_doc_text_eval.py` |
| 结果 json | `.cache/doc_after.json`、`.cache/persona_*`（旁人设实验）、051 `eval/doc_*` |

> 评测页与训练页的 gold 由正则生成，存在稀疏/噪声；但即使按“能抽出来”的字段看，三轮训练也全部 0 命中，结论不变。
