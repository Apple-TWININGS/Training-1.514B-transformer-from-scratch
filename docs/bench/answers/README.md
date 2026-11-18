# 答卷与判分归档

这里存的是 1.5B SFT 各版本的**逐题答卷 + 判分结果**，供复核与复现。

## 结构

```
sft_v3/            50% 基座（step 91k）+ 190k 数据
  sft_v3_610.json          汇总（v3/tool/supp 三卷的 ok/n）
  sft_v3_610_v3.jsonl      285 题
  sft_v3_610_tool.jsonl    125 题
  sft_v3_610_supp.jsonl    200 题

sft_v4/            56.7% 基座（step 103,720）+ 同一份 190k 数据
  （同上四份）
```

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
