import collections
import json
import pathlib

V3 = pathlib.Path("/root/autodl-tmp/sft/v3_195k.jsonl")     # v4 原数据 189,894 条
V6C = pathlib.Path("/root/autodl-tmp/sft/v6c.jsonl")        # 英文 vocab/grammar/qa 来源
DOLLY = pathlib.Path("/root/autodl-tmp/sft/english_qa_dolly.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v4plus_en.jsonl")

EN_TAGS = {"english_vocab", "english_grammar", "english_qa"}
rows = []
with V3.open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))
base_n = len(rows)
print("v4 原数据:", base_n)

en = []
with V6C.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("tag") in EN_TAGS:
            en.append(r)
print("v6c 英文:", len(en))

dolly = [json.loads(l) for l in DOLLY.read_text(encoding="utf-8").splitlines() if l.strip()]
print("dolly 英文:", len(dolly))

rows += en + dolly
total = len(rows)
print(f"合计 {total:,} · 英文 {len(en)+len(dolly):,} = {(len(en)+len(dolly))/total*100:.1f}%")

OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
print("已写", OUT, f"{OUT.stat().st_size/1e6:.0f} MB")
print("步数（batch 8）:", total // 8)
