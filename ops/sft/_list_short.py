"""列出「拿回来」的那 29 条短句（题 + 原答），供逐条续写。"""
import json

rows = [json.loads(l) for l in open("docs/sft/shen_picked.jsonl", encoding="utf-8")]
for i, r in enumerate(rows, 1):
    meta = r.get("_meta", {})
    tier = meta.get("tier", "手挑长答")
    if tier != "拿回来（短句语气）":
        continue
    q = r["prompt"].replace("\n", " ")[:46]
    print(f"{i:>2}. [{len(r['answer'])}字] 题：{q}")
    print(f"    答：{r['answer']}")
