# -*- coding: utf-8 -*-
"""fixed6：按 223k 时代（v8i4）桶分布逐桶拟合，数据源换成清洗后语料。

旧分布来源：/root/_v7_full16*.log 的 SAMPLER_SELFTEST（多次采样平均）。
"""
import json, os, pathlib, shutil

SRC = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d")
FIX2 = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6")

# 223k 时代权重（%），来自旧 run 日志多次自检的平均值
OLD = {
    "new_zh": 46.4, "new_zh_mnbvc": 10.5, "new_subject": 1.2, "new_k12": 0.1,
    "new_foreign_en": 5.1, "new_foreign_code": 6.3, "new_encyclopedia": 5.0,
    "new_foreign_math": 3.9, "replay_en": 6.5, "replay_code": 6.2,
    "replay_math": 3.2, "replay_zh": 1.2, "agent_traj": 0.9, "table_rag": 1.0,
    "instr": 1.6, "new_behavior": 0.2, "extra_zh_story": 0.4, "new_project_code": 0.2,
}
total = sum(OLD.values())
OLD["new_zh"] += round(100.0 - total, 2)   # 归一化到 100
assert abs(sum(OLD.values()) - 100.0) < 1e-6, sum(OLD.values())

REM = 9800 * 196608  # 剩余约 9,800 步

man = json.loads((FIX2 / "manifest.json").read_text(encoding="utf-8"))
T = man["total_sample_weight"]
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

def link(name, src_dir):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.glob("*.bin")):
        dst = d / f.name
        if not dst.exists():
            os.symlink(str(f), dst)
    toks = sum(f.stat().st_size // 2 for f in sorted(src_dir.glob("*.bin")))
    return {"shards": [{"file": f.name, "tokens": f.stat().st_size // 2} for f in sorted(src_dir.glob("*.bin"))],
            "train_tokens": toks, "sample_weight": 0}

profiles = {}
for name in OLD:
    src = FIX2 / name if (FIX2 / name).exists() else SRC / name
    if not src.exists():
        print("MISSING", name); continue
    profiles[name] = link(name, src)

for name, p in profiles.items():
    p["sample_weight"] = int(round(T * OLD.get(name, 0.0) / 100))
s = sum(p["sample_weight"] for p in profiles.values())
profiles["new_zh"]["sample_weight"] += T - s

man6 = {"eos": man["eos"], "vocab_size": man["vocab_size"], "tokenizer": man["tokenizer"],
        "corpus_version": "v8ianneal-fixed6-223kfit-20261213",
        "profiles": profiles,
        "total_train_tokens": sum(p["train_tokens"] for p in profiles.values()),
        "total_sample_weight": sum(p["sample_weight"] for p in profiles.values()),
        "notes": "fixed6: fit 223k-era v8i4 bucket distribution on cleaned corpora"}
(OUT / "manifest.json").write_text(json.dumps(man6, ensure_ascii=False, indent=1), encoding="utf-8")

print("sum", man6["total_sample_weight"] == T, "buckets", len(profiles))
for k, p in sorted(profiles.items(), key=lambda x: -x[1]["sample_weight"]):
    ep = p["sample_weight"] * REM / T / p["train_tokens"] if p["train_tokens"] else 0
    print(f"  {k:22s} {100*p['sample_weight']/T:6.2f}%  pool={p['train_tokens']/1e6:9.1f}M  epochs={ep:6.3f}")
