"""建 SFT 输入文件：旧的 3202 条（去哨兵）+ 新的 14020 条 = 合并语料。
关键：sft_eos.py 的输入**必须不带哨兵**（它会自己追加），所以旧的 3202 条要剥掉 \ue000。
产物：小模型语料\out\sft-merged.json
"""
import json
import pathlib
import sys
from collections import Counter

OLD = pathlib.Path(r"D:\my_projects\_eos_evidence\sft-eos\cont-eos-data.json")
NEW = pathlib.Path(r"D:\My Works\小模型语料\out\sft-cont-data.json")
OUT = pathlib.Path(r"D:\My Works\小模型语料\out\sft-merged.json")
SENT = "\ue000"

old = json.loads(OLD.read_text(encoding="utf-8"))["sft"]
new = json.loads(NEW.read_text(encoding="utf-8"))["sft"]
print(f"旧 {len(old)} 条  新 {len(new)} 条")

# 旧数据去哨兵
n_sent = 0
old_clean = []
for x in old:
    a = str(x.get("answer", ""))
    if a.endswith(SENT):
        a = a[: -len(SENT)]
        n_sent += 1
    old_clean.append({"prompt": x["prompt"], "answer": a,
                      "kind": x.get("kind", "continuation"),
                      "source": x.get("source", "old"),
                      "subject": x.get("subject", "note")})
print(f"  旧数据剥掉哨兵的 {n_sent} 条")

seen = set()
merged = []
dups = 0
for x in old_clean + new:
    k = (x["prompt"], x["answer"])
    if k in seen:
        dups += 1
        continue
    seen.add(k)
    merged.append({"prompt": x["prompt"], "answer": x["answer"],
                   "kind": "continuation", "source": str(x.get("source", "")),
                   "subject": str(x.get("subject", "note"))})
print(f"  跳过重复 {dups} 条 ⇒ 合并 {len(merged)} 条")

OUT.write_text(json.dumps({"sft": merged}, ensure_ascii=False, indent=1),
               encoding="utf-8", newline="\n")

# ══ 验证：这是 sft_eos.py 的输入，必须满足它的前提 ══
raw = OUT.read_bytes()
d = json.loads(raw.decode("utf-8"))["sft"]
prob = []
if raw[:3] == b"\xef\xbb\xbf": prob.append("有 BOM")
if raw.count(bytes([13])): prob.append("有 CR")
sent_left = sum(1 for x in d if SENT in x["answer"] or SENT in x["prompt"])
if sent_left: prob.append(f"残留哨兵 {sent_left} 条")
keys_bad = sum(1 for x in d if set(x) != {"prompt", "answer", "kind", "source", "subject"})
if keys_bad: prob.append(f"键异常 {keys_bad}")
empty = sum(1 for x in d if not x["prompt"].strip() or not x["answer"].strip())
if empty: prob.append(f"空值 {empty}")
kinds = Counter(x["kind"] for x in d)
subs = Counter(x["subject"] for x in d)
print(f"\n产物 {OUT.name}: {len(raw):,} 字节, {len(d)} 条")
print(f"  BOM={raw[:3] == b'\xef\xbb\xbf'}  CR={raw.count(bytes([13]))}")
print(f"  残留哨兵: {sent_left}   （必须 0 —— sft_eos.py 只会「追加」，输入带哨兵就会变双哨兵）")
print(f"  kind={dict(kinds)}  subject={dict(subs)}")
pl = [len(x["prompt"]) for x in d]; al = [len(x["answer"]) for x in d]
print(f"  prompt {min(pl)}/{max(pl)}/均{sum(pl)/len(pl):.1f}   answer {min(al)}/{max(al)}/均{sum(al)/len(al):.1f}")
print(f"  预估 token（字符级 1:1）: {sum(pl)+sum(al):,}  ⇒ 一个 epoch 约 {(sum(pl)+sum(al))/76829:.1f} 秒")
print("\n结论: " + ("✅ 可直接作为 sft_eos.py 的 --data 输入" if not prob else "❌ " + "; ".join(prob)))
