"""把 shen_86.json 里「推荐」那几条打印出来，方便贴给用户看（只读）。"""
import json

rows = json.load(open(r"docs\sft\shen_86.json", encoding="utf-8"))
rec = [r for r in rows if r.get("tier") == "推荐"]
print(f"推荐 {len(rec)} 条")
for r in rec:
    q = r["prompt"].replace("\n", " ")[:40]
    a = r["answer"].replace("\n", " ")[:44]
    print(f"  {r['old_tokens']:>4}t | {q}")
    print(f"         → {a}")
