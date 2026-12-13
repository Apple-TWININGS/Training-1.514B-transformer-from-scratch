# -*- coding: utf-8 -*-
"""fixed6：9 桶（大桶 + 4 个 misc 合并桶），行为/教学上调，百科下调。"""
import json, os, pathlib, shutil

SRC = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d")
FIX2 = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6")

BIG = {
    "new_zh": 30.3, "new_encyclopedia": 18.0,
    "replay_code": 7.2, "new_foreign_code": 2.7, "code_pairs": 3.6, "extra_multilang_code": 4.5,
    "replay_en": 5.0, "new_foreign_en": 4.0, "new_zh_mnbvc": 3.0,
}
MISC = {
    "misc_cn_edu": {"new_edu_zh": 2.2, "new_subject": 1.2, "new_k12": 0.5,
                     "new_story_zh": 0.3, "new_fiction_zh": 0.5, "new_dialogue_zh": 1.6},
    "misc_behavior": {"instr": 3.15, "agent_traj": 1.2, "table_rag": 1.2,
                       "new_behavior": 0.5, "new_project_code": 0.4, "new_user_dialogue": 0.05},
    "misc_math": {"new_foreign_math": 2.0, "replay_math": 2.0, "new_math_zh": 1.5, "new_reason_zh": 0.8},
    "misc_domain": {"new_law_zh": 0.9, "new_oss_zh": 0.9, "new_zh_tech": 0.7,
                     "new_bio_zh": 0.05, "new_api_know": 0.03, "new_letter": 0.01, "new_letter_zh": 0.01},
}
ALL = dict(BIG)
for g, subs in MISC.items():
    ALL[g] = round(sum(subs.values()), 2)
assert abs(sum(ALL.values()) - 100.0) < 1e-6, sum(ALL.values())

man = json.loads((FIX2 / "manifest.json").read_text(encoding="utf-8"))
T = man["total_sample_weight"]
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

def link_dir(name, pairs):
    """pairs: [(src_dir, prefix)]；文件软链名加前缀便于追溯。"""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    shards = []
    for src_dir, prefix in pairs:
        for f in sorted(src_dir.glob("*.bin")):
            dst = d / f"{prefix}__{f.name}"
            if not dst.exists():
                os.symlink(str(f), dst)
            shards.append({"file": dst.name, "tokens": f.stat().st_size // 2})
    return {"shards": shards, "train_tokens": sum(s["tokens"] for s in shards), "sample_weight": 0}

profiles = {}
for name in BIG:
    src = FIX2 / name if (FIX2 / name).exists() else SRC / name
    profiles[name] = link_dir(name, [(src, name)])
for g, subs in MISC.items():
    pairs = []
    for sub in subs:
        src = SRC / sub if (SRC / sub).exists() else FIX2 / sub
        if not src.exists():
            print("MISSING", sub); continue
        pairs.append((src, sub))
    profiles[g] = link_dir(g, pairs)

for name, p in profiles.items():
    p["sample_weight"] = int(round(T * ALL[name] / 100))
s = sum(p["sample_weight"] for p in profiles.values())
profiles["new_zh"]["sample_weight"] += T - s

man6 = {"eos": man["eos"], "vocab_size": man["vocab_size"], "tokenizer": man["tokenizer"],
        "corpus_version": "v8ianneal-fixed6-grouped-20261213",
        "profiles": profiles,
        "total_train_tokens": sum(p["train_tokens"] for p in profiles.values()),
        "total_sample_weight": sum(p["sample_weight"] for p in profiles.values()),
        "notes": "fixed6 grouped: 9 buckets; behavior 6.5, cn_edu 6.3, wiki 18"}
(OUT / "manifest.json").write_text(json.dumps(man6, ensure_ascii=False, indent=1), encoding="utf-8")

REM = 9800 * 196608
print("sum_ok", man6["total_sample_weight"] == T, "bucket_count", len(profiles))
for k, p in sorted(profiles.items(), key=lambda x: -x[1]["sample_weight"]):
    ep = p["sample_weight"] * REM / T / p["train_tokens"] if p["train_tokens"] else 0
    print(f"  {k:20s} {100*p['sample_weight']/T:6.2f}%  pool={p['train_tokens']/1e6:9.1f}M  epochs={ep:6.3f}")
