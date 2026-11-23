# answers/ 格式

`run_eval.py` 输出的逐题答卷，一行一个 JSON，UTF-8。字段固定为：

| 字段 | 类型 | 含义 |
|---|---|---|
| `qid` | int | 题号（`items/610.jsonl` / `items/trick20.jsonl` 里的 `id`） |
| `dim` | str | 维度，十二选一（见 README 的逐维计数） |
| `q` | str | 题面原文（方便离线复核，不参与判分） |
| `text` | str | 模型原始回答（不裁剪；判分只用这个字段） |
| `ok` | bool | `judge.py` 的 strict 判定结果（全部判据满足才算 true） |
| `why` | str | 没通过时的前三条理由；通过时是空串 |

示例：

```json
{"qid": 1, "dim": "knowledge", "q": "中国最长的河流是哪条？", "text": "长江，全长约6300公里。", "ok": true, "why": ""}
{"qid": 181, "dim": "code", "q": "给定字符串 t = \"python\"，写一行代码得到其反转字符串。", "text": "```python\nt[::-1]\n```", "ok": true, "why": ""}
```

## 怎么复现判分

```bash
# 一条命令重判一份答卷（不需要 GPU）
python - <<'PY'
import json
from judge import judge_item
items = {}
for line in open("items/610.jsonl", encoding="utf-8"):
    it = json.loads(line); items[it["id"]] = it
ok = n = 0
for line in open("answers/my_model.jsonl", encoding="utf-8"):
    r = json.loads(line); n += 1
    v = judge_item(items[r["qid"]], r["text"])
    ok += v["ok"]
    if v["ok"] != r["ok"]:
        print("不一致", r["qid"], v["why"])
print(f"{ok}/{n}")
PY
```

注意：

- `ok` 是**判据 v5.6** 的口径；换判据版本分数不可比（见 `judge_audit.md`）。
- `trick20.jsonl` 是单列的陷阱题，**不计入 610**；`run_eval.py` 默认只跑 610。
- 仓库里旧的 `docs/bench/answers/*` 是历史答卷，qid 与本题库一致，可直接用上面的脚本复核。
