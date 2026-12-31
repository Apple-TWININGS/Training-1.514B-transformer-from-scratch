# -*- coding: utf-8 -*-
import sys, re, random, collections
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import pyarrow.parquet as pq
import zh_edu_clean as Z

pf = pq.ParquetFile("/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet")
rng = random.Random(20261221)
idxs = sorted(rng.sample(range(pf.metadata.num_row_groups), 20))
rows = []
for i in idxs:
    recs = pf.read_row_group(i).to_pylist()
    rows.extend(rng.sample(recs, min(len(recs), 60)))
    if len(rows) >= 1200: break
rows = rows[:1200]

for r in rows:
    t, _ = Z.preclean(r["text"] or "")
    f = Z.analyze(t)
    reason = Z.gate(f)
    if reason in ("ad_seo", "nav_boilerplate", "seo_farm", "template_farm"):
        m = {}
        for nm, rx in [("ad3", Z.AD3), ("ad2", Z.AD2), ("nav3", Z.NAV3), ("nav2", Z.NAV2), ("seo3", Z.SEO3), ("seo1", Z.SEO1), ("tmpl", Z.TMPL)]:
            hits = rx.findall(t)
            if hits:
                m[nm] = collections.Counter(hits).most_common(10)
        print(f"[{reason}] src={r['source']} len={f['len']} matches={m}")
        print("    ", t[:110].replace("\n", " "))
