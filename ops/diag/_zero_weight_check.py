import json
import pathlib

NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
P = json.load(open("/root/v21/v21_profiles_v3.json", encoding="utf-8"))

targets = ["zh_extra", "news", "law_extra", "philosophy_zh",
           "skypile_019", "skypile_worker", "md_news", "forum", "ic2_news",
           "law_zh", "law_zh2", "md_law", "md_gov", "md_finance", "med", "med2",
           "my_docs", "ml_zh", "ml_doc_zh", "dl_ref"]

print("%-16s %10s %8s %8s  %s" % ("profile", "表内masked", "片数", "原始token", "掩码目录"))
for k in targets:
    root = NEW if (NEW / k).is_dir() else (V20 if (V20 / k).is_dir() else None)
    if root is None:
        print("%-16s %10s %8s %8s  %s" % (k, "%.1fM" % ((P.get(k) or {}).get("masked_tokens", 0) / 1e6),
                                          "-", "-", "**盘上无目录**"))
        continue
    bins = [b for b in sorted((root / k).glob("*.bin")) if b.stat().st_size > (1 << 20)]
    tb = sum(b.stat().st_size for b in bins) // 2
    mdir = pathlib.Path("/root/v21/masks") / k
    mf = [x.name for x in mdir.glob("*.npy")] if mdir.is_dir() else []
    print("%-16s %10.1fM %8d %9.1fM  %s"
          % (k, (P.get(k) or {}).get("masked_tokens", 0) / 1e6, len(bins), tb / 1e6,
             (",".join(mf) if mf else "**无**")))
