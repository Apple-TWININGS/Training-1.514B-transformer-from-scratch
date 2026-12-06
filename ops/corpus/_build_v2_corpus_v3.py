# -*- coding: utf-8 -*-
"""组装 corpus-v2-full-v3：新 10B(降采样) + extras(百科/共情/文言) + 行为桶 + 回放。

权重（token，总和 12.5B = resume93 -> 45.825B 的剩余预算）：
  new_zh            9.50B  (76.0%)
  extra_knowledge   0.30B  (2.4%)   百科/知识（Wikipedia 等）
  extra_empathy     0.15B  (1.2%)   知乎事实型共情（不进知识桶）
  extra_style       0.05B  (0.4%)   文言/半文言，≤extras 10%
  agent_traj        0.38B  (3.0%)
  table_rag         0.45B  (3.6%)
  instr             0.20B  (1.6%)
  replay_book       0.65B  (5.2%)
  replay_code       0.38B  (3.0%)
  replay_math       0.12B  (1.0%)
  replay_en         0.20B  (1.6%)
  replay_wiki       0.07B  (0.6%)
  replay_qa         0.05B  (0.4%)
  replay_dialog     0.005B (0.04%)
回放合计 1.475B = 11.8%（上一版 33.8%），防止复读机化。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = "/root/autodl-tmp"
BASE = ROOT + "/corpus-v2-full"          # 里面已有 new_zh/replay_*/agent/table/instr
EXTRA_BUCKETS = ROOT + "/corpus-v2-buckets/extras"
OUT = ROOT + "/corpus-v2-full-v3"

W = {
    "new_zh": 9.50e9,
    "extra_knowledge": 0.30e9,
    "extra_empathy": 0.15e9,
    "extra_style": 0.05e9,
    "agent_traj": 0.38e9,
    "table_rag": 0.45e9,
    "instr": 0.20e9,
    "replay_book": 0.65e9,
    "replay_code": 0.38e9,
    "replay_math": 0.12e9,
    "replay_en": 0.20e9,
    "replay_wiki": 0.07e9,
    "replay_qa": 0.05e9,
    "replay_dialog": 0.005e9,
}


def main():
    man = json.loads(open(BASE + "/manifest.json", encoding="utf-8").read())
    ext = json.loads(open(EXTRA_BUCKETS + "/manifest.json", encoding="utf-8").read())
    profiles = {}
    if OUT in (os.path.join(ROOT, ".."),):
        pass
    os.makedirs(OUT, exist_ok=True)
    for name, info in man["profiles"].items():
        src = BASE + "/" + name
        dst = OUT + "/" + name
        if not os.path.exists(dst):
            os.symlink(os.path.realpath(src), dst)
        profiles[name] = {"shards": info["shards"], "train_tokens": info["train_tokens"],
                          "sample_weight": W.get(name, 0.0)}
    for name, info in ext["profiles"].items():
        src = EXTRA_BUCKETS + "/" + name
        dst = OUT + "/" + name
        if not os.path.exists(dst):
            os.symlink(os.path.realpath(src), dst)
        profiles[name] = {"shards": info["shards"], "train_tokens": info["train_tokens"],
                          "sample_weight": W.get(name, 0.0)}
    missing = [k for k in W if k not in profiles]
    assert not missing, missing
    total_w = sum(v["sample_weight"] for v in profiles.values())
    out_man = {"eos": 1, "vocab_size": 65536, "tokenizer": man["tokenizer"],
               "corpus_version": "v2-full-v3-20261203",
               "profiles": profiles,
               "total_train_tokens": sum(v["train_tokens"] for v in profiles.values()),
               "total_sample_weight": total_w}
    open(OUT + "/manifest.json", "w", encoding="utf-8").write(
        json.dumps(out_man, ensure_ascii=False, indent=1))
    print("weights", {k: round(v / 1e9, 3) for k, v in W.items()}, "TOTAL", round(total_w / 1e9, 3), "B")
    sys.path.insert(0, "/root/repo/ops/train")
    from _v2_sampler import V2Sampler
    import collections
    s = V2Sampler(OUT, seed=1234)
    c = collections.Counter()
    for _ in range(4000):
        s.next_tokens(1)
        c[s.last_prof] += 1
    tot = sum(c.values())
    print("dry-run shares", {k: round(v / tot * 100, 2) for k, v in c.most_common()})
    print("OK", OUT)


if __name__ == "__main__":
    main()
