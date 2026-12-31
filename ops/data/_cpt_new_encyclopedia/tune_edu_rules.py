# -*- coding: utf-8 -*-
import sys, re, random, collections, json
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import pyarrow.parquet as pq
from zh_edu_clean import preclean, analyze, gate

p = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet"
rng = random.Random(20261221)
pf = pq.ParquetFile(p)
nrg = pf.metadata.num_row_groups
idxs = sorted(rng.sample(range(nrg), 20))
rows = []
for i in idxs:
    recs = pf.read_row_group(i).to_pylist()
    rows.extend(rng.sample(recs, min(len(recs), 60)))
    if len(rows) >= 1200: break
rows = rows[:1200]
reasons = collections.Counter(); bysrc = collections.defaultdict(collections.Counter)
examples = collections.defaultdict(list)
kept_chars = 0; kept_raw = 0
scored = []
for r in rows:
    raw = r["text"] or ""
    t, info = preclean(raw)
    f = analyze(t)
    reason = gate(f)
    if reason:
        reasons[reason] += 1
        bysrc[r["source"]][reason] += 1
        if len(examples[reason]) < 4:
            examples[reason].append((r["source"], round(r["score"], 3), f["len"], raw[:300], t[:200]))
        if reason in ("ad_seo", "nav_boilerplate", "seo_farm", "template_farm", "duplicate_internal", "garble_moji", "low_info_digits"):
            scored.append((reason, r["source"], f["ad3"], f["ad2"], f["nav3"], f["nav2"], f["seo3"], f["tmpl"], f["len"], raw[:200]))
    else:
        kept_chars += len(t); kept_raw += len(raw)
kept = 1200 - sum(reasons.values())
print("sampled", len(rows), "kept", kept, "=", round(kept / len(rows) * 100, 1), "%")
print("reasons:", reasons.most_common())
print("kept chars", kept_chars, "avg", kept_chars / max(kept, 1), "raw kept avg", kept_raw / max(kept, 1))
for s, c in bysrc.items():
    print(f"  {s:16s} drop={sum(c.values())}/{sum(1 for r in rows if r['source']==s)} {dict(c)}")
for reason, ex in examples.items():
    print("\n=== ", reason)
    for e in ex:
        print(f"  [{e[0]} s={e[1]} len={e[2]}] RAW: {e[3]!r}")
        print(f"       CLEAN: {e[4]!r}")
