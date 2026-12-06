# -*- coding: utf-8 -*-
"""Build corpus-v2-full-v8i4 (CPT v8) from the audited/cleaned sources.

v8 changes vs v7: extra_empathy (mislabeled Zhihu long-form) is replaced by the
filtered extra_zh_story bucket; true empathy data goes to SFT, not CPT.

Expects bins produced on 019 under --bins-dir:
  encyclopedia/, books/, en/, code/, math/, new_behavior/toolfmt_new/
and the existing 002 sources (ladder_10b_final, corpus-v21, new4, zhwiki_clean,
corpus-v2-full-v6d, table_rag_clean). Writes symlink profile dirs + manifest.

Usage:
  python ops/corpus/_build_v7.py --out /root/autodl-tmp/corpus-v2-full-v7 \
      --bins-dir /root/autodl-tmp/new_ext/bins --weights weights_v7.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path("/root/autodl-tmp")

# profile -> list of (root, subdir) or (root, subdir, glob)
SOURCES = {
    "new_zh":          [(ROOT / "v8i2_zh_clean", "")],
    "new_zh_mnbvc":    [(ROOT / "v8i2_mnbvc_clean", "")],
    "new_subject":      [(ROOT / "v8i2_subject_clean", "")],
    "new_letter":       [(ROOT / "v8i2_new_letter", "")],
    "new_instr_zh":     [(ROOT / "v8i4_instr_zh", "")],
    "new_project_code": [(ROOT / "v8i3_project_code_full", "")],
    "new_user_dialogue":[(ROOT / "v8i2_user_dialogue", "")],
    "new_k12":          [(ROOT / "v8i3_k12_final", "")],
    "new_foreign_en":   [(ROOT / "new_en_dedup", "")],
    "new_foreign_code": [(ROOT / "v8h_new_foreign_code_f", "")],
    "new_encyclopedia": [("BINS", "encyclopedia")],
    
    "new_foreign_math": [(ROOT / "new_cot_clean", "")],
    "replay_en":        [(ROOT / "corpus-v21", "en_edu"), (ROOT / "corpus-v21", "dl_en")],
    "replay_code":      [(ROOT / "v8i4_replay_code_clean", "")],
    "replay_math":      [(ROOT / "v8i4_replay_math_clean", "")],
    "replay_zh":        [(ROOT / "v8h_replay_zh_clean", "")],
    "agent_traj":       [(ROOT / "corpus-v2-full-v6d", "agent_traj")],
    "table_rag":        [(ROOT / "table_rag_clean", "")],
    "instr":            [(ROOT / "corpus-v2-full-v6d", "instr")],
    "new_behavior":     [("BINS", "new_behavior/toolfmt_new")],
    "extra_zh_story":   [(ROOT / "extra_zh_story_clean", "")],
}

# default target weights (tokens); adjust after actual token counts
DEFAULT_WEIGHTS = {
    
    "new_zh": 5.8000e9,
    "new_zh_mnbvc": 1.30e9,
    "new_subject": 0.150e9,
    "new_letter": 0.0006e9,
    "new_user_dialogue": 0.0002e9,
    "new_k12": 0.015e9,
    "new_project_code": 0.035e9,
    "new_instr_zh": 0.0002e9,
    "new_foreign_en": 0.68e9,
    "new_encyclopedia": 0.60e9,
    "new_books": 0.40e9,
    
    "new_foreign_math": 0.49e9,
    "new_foreign_code": 0.782e9,
    "replay_en": 0.80e9,
    "replay_code": 0.80e9,
    "replay_math": 0.40e9,
    "replay_zh": 0.157e9,
    "agent_traj": 0.38e9,
    "table_rag": 0.45e9,
    "instr": 0.20e9,
    "new_behavior": 0.020e9,
    "extra_zh_story": 0.05e9,
}


def iter_bins(path: pathlib.Path):
    if not path.is_dir():
        return
    for f in sorted(path.glob("*.bin")):
        try:
            sz = f.stat().st_size
        except OSError:
            continue
        if sz < 2:
            continue
        yield f, sz // 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "corpus-v2-full-v7"))
    ap.add_argument("--bins-dir", default=str(ROOT / "new_ext" / "bins"))
    ap.add_argument("--weights", default="")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    bins = pathlib.Path(a.bins_dir)
    weights = dict(DEFAULT_WEIGHTS)
    if a.weights:
        weights.update(json.loads(pathlib.Path(a.weights).read_text(encoding="utf-8")))
    tokenizer = str((ROOT / "tokenizer65k" / "tokenizer.json").resolve())
    out.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for prof, srcs in SOURCES.items():
        dst = out / prof
        dst.mkdir(parents=True, exist_ok=True)
        shards = []
        for entry in srcs:
            if entry[0] == "BINS":
                root, sub = bins, entry[1]
            else:
                root, sub = entry[0], entry[1]
            src = pathlib.Path(root) / sub if sub else pathlib.Path(root)
            for f, tok in iter_bins(src):
                link = dst / f"{src.name}__{f.name}"
                if not link.exists():
                    os.symlink(str(f.resolve()), link)
                shards.append({"file": link.name, "tokens": tok})
        tok = sum(x["tokens"] for x in shards)
        profiles[prof] = {"shards": shards, "train_tokens": tok,
                          "sample_weight": float(weights.get(prof, 0.0))}
    empty = [p for p in profiles if not profiles[p]["shards"]]
    for p in empty:
        profiles[p]["sample_weight"] = 0.0
    if empty:
        print("empty profiles (weight set 0):", empty)
    tw = sum(v["sample_weight"] for v in profiles.values())
    replay = sum(v["sample_weight"] for k, v in profiles.items() if k.startswith("replay"))
    print(f"total weights {tw/1e9:.3f}B | replay {100*replay/tw:.1f}%")
    for k, v in sorted(profiles.items(), key=lambda kv: -kv[1]["sample_weight"]):
        w = v["sample_weight"]
        data = v["train_tokens"]
        epochs = w / max(1, data)
        print(f"  {k:18s} w={w/1e9:6.3f}B data={data/1e9:6.3f}B epochs={epochs:5.2f} shards={len(v['shards'])}")
    man = {"eos": 1, "vocab_size": 65536, "tokenizer": tokenizer,
           "corpus_version": "v2-full-v7-20261204", "profiles": profiles,
           "total_train_tokens": sum(v["train_tokens"] for v in profiles.values()),
           "total_sample_weight": tw}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
