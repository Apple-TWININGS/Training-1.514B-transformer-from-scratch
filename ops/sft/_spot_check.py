"""抽查解析后的最终集：最长那条是谁、几个关键条目长什么样。"""
import json

rows = [json.loads(l) for l in open("docs/sft/shen_sft_final_v2.jsonl", encoding="utf-8")]
rows_sorted = sorted(rows, key=lambda r: -len(r["answer"]))
print("最长 3 条：")
for r in rows_sorted[:3]:
    m = r["_meta"]
    print(f"  [{m.get('review_index')}] {len(r['answer'])} 字 merge={m.get('merge')} 题={r['prompt'][:30]!r}")
    print(f"      {r['answer'][:160]!r}")

print("\n关键条目：")
for idx in (10, 11, 15, 23, 36):
    hit = [r for r in rows if r["_meta"].get("review_index") == idx]
    if not hit:
        print(f"  [{idx}] 已删除")
        continue
    r = hit[0]
    print(f"  [{idx}] merge={r['_meta'].get('merge')} → {r['answer'][:80]}")
