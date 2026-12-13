# -*- coding: utf-8 -*-
"""在 002 上构建 fixed4 语料：fixed2 全部桶 + 4.5% 行为 replay（软链，不复制数据）。

输出：/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed4/
"""
import json, os, pathlib, shutil

BASE = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2")
SRC = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed4")

# 目标权重（%）：知识/代码/英文/中文保持 fixed2 比例，压缩 4.5% 给行为桶
NEW_W = {
    "new_encyclopedia": 37.0, "new_zh": 28.0, "replay_code": 7.2, "new_foreign_code": 2.7,
    "code_pairs": 3.6, "extra_multilang_code": 4.5, "replay_en": 5.0, "new_foreign_en": 4.0,
    "new_zh_mnbvc": 0.5, "new_subject": 0.5, "new_edu_zh": 1.5, "extra_zh_story": 0.8,
    "new_k12": 0.2,
    # 行为 replay（4.5%）
    "instr": 2.4, "agent_traj": 0.5, "table_rag": 0.5,
    "replay_math": 0.5, "new_math_zh": 0.3, "new_reason_zh": 0.15, "new_dialogue_zh": 0.15,
}

man = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
profiles = man["profiles"]
T = man["total_sample_weight"]

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

new_profiles = {}
for name, prof in profiles.items():
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for sh in prof["shards"]:
        src = BASE / name / sh["file"]
        dst = d / sh["file"]
        if not dst.exists():
            os.symlink(str(src), dst)
    card = dict(prof)
    card["shards"] = [{"file": sh["file"], "tokens": sh["tokens"]} for sh in prof["shards"]]
    card["sample_weight"] = int(round(T * NEW_W.get(name, 0.0) / 100))
    card["train_tokens"] = sum(s["tokens"] for s in card["shards"])
    new_profiles[name] = card

for name in ("instr", "agent_traj", "table_rag", "replay_math",
             "new_math_zh", "new_reason_zh", "new_dialogue_zh"):
    src_dir = SRC / name
    if not src_dir.exists():
        print("MISSING", name)
        continue
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    shards = []
    for f in sorted(src_dir.glob("*.bin")):
        dst = d / f.name
        if not dst.exists():
            os.symlink(str(f), dst)
        shards.append({"file": f.name, "tokens": f.stat().st_size // 2})
    new_profiles[name] = {
        "shards": shards,
        "train_tokens": sum(s["tokens"] for s in shards),
        "sample_weight": int(round(T * NEW_W[name] / 100)),
    }

# 余额并入 new_zh，保证总和不变
s = sum(p["sample_weight"] for p in new_profiles.values())
new_profiles["new_zh"]["sample_weight"] += T - s

man4 = {
    "eos": man["eos"], "vocab_size": man["vocab_size"], "tokenizer": man["tokenizer"],
    "corpus_version": "v8ianneal-fixed4-20261213",
    "profiles": new_profiles,
    "total_train_tokens": sum(p["train_tokens"] for p in new_profiles.values()),
    "total_sample_weight": sum(p["sample_weight"] for p in new_profiles.values()),
    "notes": "fixed4: fixed2 + 4.5% behavior replay (instr/agent/table/math/dialogue) for continuing 222k->233078",
}
(OUT / "manifest.json").write_text(json.dumps(man4, ensure_ascii=False, indent=1), encoding="utf-8")

print("total_weight", man4["total_sample_weight"], "T", T)
for k, p in sorted(new_profiles.items(), key=lambda x: -x[1]["sample_weight"]):
    if p["sample_weight"]:
        print(f"  {k:22s} {100*p['sample_weight']/T:5.2f}%  shards={len(p['shards'])}  tokens={p['train_tokens']/1e6:.1f}M")
zeros = [k for k, p in new_profiles.items() if p["sample_weight"] == 0]
print("zero-weight buckets:", zeros)
print("epochs:")
for k, pp in sorted(new_profiles.items(), key=lambda x: -x[1]["sample_weight"]):
    if pp["train_tokens"] and pp["sample_weight"]:
        print(f"  {k:22s} {pp['sample_weight']/pp['train_tokens']:.2f}")
