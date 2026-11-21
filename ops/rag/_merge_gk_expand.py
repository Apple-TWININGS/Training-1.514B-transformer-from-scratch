# -*- coding: utf-8 -*-
"""把 API 扩写结果写回 gk.json（2026-11-21）

· 原答案备份到 gk_short_backup.json
· 472 条短答案替换为 200-300 字长版
· 其余条目不动
"""
import json
import pathlib
import shutil

D = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\web\demo-chat")
GK = D / "gk.json"
DONE = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\sft\gk_expand_done_local.jsonl")
BAK = D / "gk_short_backup.json"

g = json.loads(GK.read_text(encoding="utf-8"))
entries = g["entries"]
by_id = {}
for e in entries:
    by_id.setdefault(e["id"], e)

#: 任务 id 是 gk001..gk472（按短答案顺序），需要按同一顺序映射回 entries
short = [e for e in entries if len(e.get("a") or "") <= 60]
for i, e in enumerate(short, 1):
    e["_task"] = f"gk{i:03d}"

done = {}
for line in DONE.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if "a_long" in r:
        done[r["id"]] = r["a_long"]

BAK.write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf-8")

replaced, skipped = 0, 0
for e in short:
    tid = e.pop("_task", None)
    txt = done.get(tid)
    if txt and 120 <= len(txt) <= 600:
        e["a_short"] = e["a"]
        e["a"] = txt
        replaced += 1
    else:
        skipped += 1

GK.write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding="utf-8")
lens = [len(e.get("a") or "") for e in entries]
print(f"替换 {replaced} 条 · 跳过 {skipped} · 总条目 {len(entries)}")
print(f"答案长度：中位 {sorted(lens)[len(lens)//2]} 字 · 最短 {min(lens)} · 最长 {max(lens)}")
print(f"≤60 字还剩 {sum(1 for x in lens if x <= 60)} 条")
