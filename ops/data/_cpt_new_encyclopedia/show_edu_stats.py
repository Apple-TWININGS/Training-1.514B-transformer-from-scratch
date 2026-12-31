import json
d = json.load(open("/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/edu_s1/clean_stats.json"))
tot = d["kept_rows"]
print("TOTAL", d["rows_total"], d["chars_total"], d["kept_rows"], d["kept_chars"], d["keep_rate_docs"])
print("DROPS", d["drop_reasons"])
ms = 0; cn = 0
for s, v in d["by_source"].items():
    m = round(v["mean_score_kept"] * tot / max(v["kept"], 1), 4)
    print(f"{s:16s} total={v['total']:6d} kept={v['kept']:6d} keep={v['keep_rate']:.4f} chars_kept={v['kept_chars']/1e6:.1f}M score_all={v['mean_score_all']:.4f} score_kept={m} drops={v['drop']}")
