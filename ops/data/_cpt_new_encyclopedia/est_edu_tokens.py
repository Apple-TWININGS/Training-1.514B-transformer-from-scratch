# -*- coding: utf-8 -*-
import sys, random
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from zh_edu_clean import preclean, analyze, gate

pf = pq.ParquetFile("/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet")
rng = random.Random(20261221)
idxs = sorted(rng.sample(range(pf.metadata.num_row_groups), 20))
rows = []
for i in idxs:
    recs = pf.read_row_group(i).to_pylist()
    rows.extend(rng.sample(recs, min(len(recs), 60)))
    if len(rows) >= 1200: break
rows = rows[:1200]
tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
kept = []
for r in rows:
    t, _ = preclean(r["text"] or "")
    if not gate(analyze(t)):
        kept.append(t)
print("kept", len(kept), "chars", sum(len(t) for t in kept))
ids = tok.encode_batch(kept, add_special_tokens=False)
toks = sum(len(e.ids) for e in ids)
print("tokens", toks, "chars/token", sum(len(t) for t in kept) / max(toks, 1), "tokens/doc", toks / len(kept))
raw_chars = 643833184
frac = len(kept) / len(rows)
est_tokens = raw_chars * frac * (toks / sum(len(t) for t in kept))
print("est shard00000 kept tokens:", int(est_tokens), "two shards ~", int(est_tokens * 2))
