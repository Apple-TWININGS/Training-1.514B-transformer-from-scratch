# judge_v5_strict —— 610 规则判据的严格版（2026-12-31）

由 `dist/judge_v5`（v5.6+patch+key1123b）**独立派生**的严格规则判分器，专门修掉 2026-12-31 审计发现的
四处"放水"（对应 `docs/bench/board610-20261231/_strict_audit.py` 的 **L4**）：

| # | 原版（judge_v5） | strict 版 |
|---|---|---|
| 1 | **短答案宽容**：正文 ≤20 字时，第一组关键词命中后，后面几组直接放过（`_gi > 0 and len(_body_chars) <= 20`） | 删除。EPC 题 "设计、设计、咨询。" 不再判对 |
| 2 | `_kw_hit`：长度 ≥4 的关键词允许**子序列**命中（字符按顺序散落就算） | 删除。`analyses` 不再命中 `analysis`、`1024` 不再命中乱算、`price` 不再命中 Python 代码 |
| 3 | `want` 首小句作为 **alias** 回退命中 | 删除 |
| 4 | 推理数值题：目标数字取 `want` 里**第一个**数字（常是"6 天/3 支笔/10 千克"） | 取 `want` 里**最后一个**数字 |

用法与 judge_v5 完全相同：

```python
import sys, json
sys.path.insert(0, "dist/judge_v5_strict")
from judge import judge_item
item = json.loads(open("dist/judge_v5_strict/bench/bench300-v3.json", encoding="utf-8").read())[0]
v = judge_item(item, "模型的回答")     # {"ok": bool, "rate": float, "why": str}
```

**注意区分**：本目录是「**规则判据**的严格版」；`docs/bench/board610.json` 里的 `_strict` 字段是另一件事
——那是「大模型语义判卷 0/1 严判」（部分对算 0），审阅时请写清是哪一个。

## 效果（同一批答卷，610-v1）

仓库 `docs/bench/board610-20261231/` 里的 S16 / S16+50M CPT 答卷：

| 判据 | S16 | S16+50M CPT (dense) | Δ |
|---|---:|---:|---:|
| judge_v5（原版） | 104 | 151 | +47 |
| **judge_v5_strict** | **82** | **131** | **+49** |

`python dist/judge_v5_strict/selftest.py` 会重算并断言这组数字（含分维与示例题）。

## 注意 / 已知边界

- strict 版仍受关键词判据固有局限影响（例如关键词出现在词沙拉/公式碎片里仍可能命中，`2^8位` 仍含 `8位`、
  `15年` 仍含 `5`），它只是把四处**机械放水**关掉；真正的语义对错请用大模型重判（LLM 0/1）。
- 与 judge_v5 的历史分数**不可直接混比**；报告里请注明 `judge_v5_strict`。
- 未包含 `judge_v6` 的 translation/tool 修补（v6 是另一条版本线，供翻译/参数日期修复用）。
- `bench/` 下题目文件是 judge_v5 的拷贝，便于独立运行；判分只用外部传入的 `item`。

## 文件

- `judge.py`、`_bench_judge_impl.py`、`_judge_reasoning_impl.py`：判分器（已打 4 处补丁）
- `bench/`：题库副本（同 judge_v5）
- `selftest.py`：复算 S16 / dense 的 strict 分数与示例断言
