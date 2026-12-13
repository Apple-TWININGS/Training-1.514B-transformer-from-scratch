# -*- coding: utf-8 -*-
"""在 002 构建 fixed5（全谱系回归）：fixed2 软链 + 全部小桶，权重精确 100%。"""
import json, os, pathlib, shutil

BASE = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2")
SRC = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed5")
REM_TOK = 10078 * 196608  # 剩余训练 token 数（约 1.98B）

W = {
    "new_encyclopedia": 23.0, "new_zh": 30.0, "new_zh_mnbvc": 3.0,
    "replay_code": 7.2, "new_foreign_code": 2.7, "code_pairs": 3.6, "extra_multilang_code": 4.5,
    "replay_en": 5.0, "new_foreign_en": 4.0,
    "new_foreign_math": 2.0, "replay_math": 2.0, "new_math_zh": 1.5, "new_reason_zh": 0.8,
    "new_k12": 0.3, "new_edu_zh": 1.5, "new_subject": 0.8,
    "new_dialogue_zh": 1.2, "new_user_dialogue": 0.03,
    "instr": 2.0, "agent_traj": 0.6, "table_rag": 0.6, "new_behavior": 0.3, "new_project_code": 0.3,
    "new_story_zh": 0.11, "new_fiction_zh": 0.22,
    "new_law_zh": 0.8, "new_oss_zh": 0.8, "new_zh_tech": 0.8, "new_bio_zh": 0.10, "new_api_know": 0.13,
    "new_letter": 0.07, "new_letter_zh": 0.04,
}
assert abs(sum(W.values()) - 100.0) < 1e-6, f"weights sum={sum(W.values())}"

man = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
T = man["total_sample_weight"]
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

new_profiles = {}
def link_profile(name, src_dir, tokens):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.glob("*.bin")):
        dst = d / f.name
        if not dst.exists():
            os.symlink(str(f), dst)
    return {"shards": [{"file": f.name, "tokens": f.stat().st_size // 2} for f in sorted(src_dir.glob("*.bin"))],
            "train_tokens": tokens, "sample_weight": 0}

for name, prof in man["profiles"].items():
    tokens = sum(s["tokens"] for s in prof["shards"])
    new_profiles[name] = link_profile(name, BASE / name, tokens)

for name in W:
    if name in new_profiles:
        continue
    src_dir = SRC / name
    if not src_dir.exists():
        print("MISSING", name)
        continue
    toks = sum(f.stat().st_size // 2 for f in src_dir.glob("*.bin"))
    new_profiles[name] = link_profile(name, src_dir, toks)

for name, p in new_profiles.items():
    p["sample_weight"] = int(round(T * W.get(name, 0.0) / 100))
s = sum(p["sample_weight"] for p in new_profiles.values())
new_profiles["new_zh"]["sample_weight"] += T - s

man5 = {"eos": man["eos"], "vocab_size": man["vocab_size"], "tokenizer": man["tokenizer"],
        "corpus_version": "v8ianneal-fixed5-20261213",
        "profiles": new_profiles,
        "total_train_tokens": sum(p["train_tokens"] for p in new_profiles.values()),
        "total_sample_weight": sum(p["sample_weight"] for p in new_profiles.values()),
        "notes": "fixed5: full spectrum return (31 buckets active), for 223k->233078"}
(OUT / "manifest.json").write_text(json.dumps(man5, ensure_ascii=False, indent=1), encoding="utf-8")

print("sum weights", man5["total_sample_weight"], "==", T, man5["total_sample_weight"] == T)
active = 0
for k, p in sorted(new_profiles.items(), key=lambda x: -x[1]["sample_weight"]):
    if p["sample_weight"]:
        active += 1
        ep = p["sample_weight"] * REM_TOK / T / p["train_tokens"] if p["train_tokens"] else 0
        print(f"  {k:22s} {100*p['sample_weight']/T:6.2f}%  pool={p['train_tokens']/1e6:8.1f}M  epochs={ep:5.2f}")
print("active buckets:", active)
print("zero:", [k for k, p in new_profiles.items() if not p["sample_weight"]])
