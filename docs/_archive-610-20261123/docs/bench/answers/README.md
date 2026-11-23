# 答卷与判分归档

这里存的是 1.5B SFT 各版本的**逐题答卷 + 判分结果**，供复核与复现。

## 结构

```
sft_v1/           50% 基座 + 194k SFT（lr 5e-6）      → 169/610
  sft_v1_610_v3.jsonl      285 题
  sft_v1_610_tool.jsonl    125 题
  sft_v1_610_supp.jsonl    200 题

sft_v2/           50% 基座 + 213k 数据                → 177/610
  （同上三份）

sft_v3/           50% 基座（step 91k）+ 190k 数据      → 195/610
  sft_v3_610.json          汇总（v3/tool/supp 三卷的 ok/n）
  sft_v3_610_v3.jsonl      285 题
  sft_v3_610_tool.jsonl    125 题
  sft_v3_610_supp.jsonl    200 题

sft_v4/           56.7% 基座（step 103,720）+ 同一份 190k 数据  → 209/610
  （同上四份）

llama32-1b/       外部对照：Llama-3.2-1B-Instruct           → 206/610
  llama-3.2-1b-instruct_610.json          汇总
  llama-3.2-1b-instruct_610_{v3,tool,supp,trick}.jsonl
  （官方 repo gated；权重取自 ModelScope 镜像，2026-11-18 重跑，判据 v5.6）
```

四版分数见 [`../board610.json`](../board610.json) 与 [`../../train/交接-20261118.md`](../../train/交接-20261118.md)：
**v1 169 → v2 177 → v3 195 → v4 209**（判据 v5.6）。

## 每行字段

| 字段 | 含义 |
|---|---|
| `qid` | 题目 id（对应 `docs/bench/bench300-v3.json` / tool_125 / supp_200） |
| `dim` | 维度（knowledge / reasoning / safety / agent / eq / domain …） |
| `q` | 题面 |
| `text` | 模型原始回答 |
| `ok` | 判分结果（true/false） |
| `why` | 判错理由（缺哪组关键词、太长、回声…） |

## 判分口径

`research/bench_judge.py`（v5.6）。要点：
code 走 assert 执行 · eq 按题面 rubric · fmt 剥「理由」尾部再量长度 ·
safety 认实质拒答 + 热线号码 · 禁用词只查答案正文。

## 复核示例

```python
import json
rows = [json.loads(l) for l in open("sft_v4/sft_v4_610_v3.jsonl", encoding="utf-8")]
for r in [x for x in rows if not x["ok"]][:5]:
    print(r["qid"], r["q"][:30], "→", r["text"][:40], "|", r["why"])
```
