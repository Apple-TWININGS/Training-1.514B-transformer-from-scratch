# -*- coding: utf-8 -*-
"""Explore V16 C-Eval val results (local)."""
from __future__ import annotations

import collections
import json
import pathlib
import statistics
import sys

OUT = pathlib.Path(__file__).resolve().parents[2] / "metrics" / "ceval_v16_20261221"


def load(tag: str):
    s = json.loads((OUT / f"v16_ceval_val_{tag}.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (OUT / f"v16_ceval_val_{tag}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    return s, rows


def main():
    tags = [t for t in ("0shot", "5shot") if (OUT / f"v16_ceval_val_{t}.json").exists()]
    for tag in tags:
        s, rows = load(tag)
        print(f"\n===== {tag} =====")
        print({k: s[k] for k in ("shots", "n_subjects", "n_items", "n_ok", "micro_acc", "macro_acc",
                                  "eval_sec", "load_sec", "total_sec", "sec_per_item",
                                  "max_gpu_alloc_gb", "started_at", "finished_at")})
        print("categories:", json.dumps(s["categories"], ensure_ascii=False, indent=1))
        print("pred_dist:", s["pred_dist"], "unparsed:", s["unparsed"],
              "strict_agree:", s["strict_parser_agree"], "strict_acc:", s["strict_parser_acc"],
              "follow:", s["answer_only_follow_rate"])
        ps = s["per_subject"]
        items = sorted(ps.items(), key=lambda kv: kv[1]["acc"])
        print("lowest 8:", [(k, v["ok"], v["n"], round(100*v["acc"],1)) for k, v in items[:8]])
        print("highest 8:", [(k, v["ok"], v["n"], round(100*v["acc"],1)) for k, v in items[-8:]])
        accs = [v["acc"] for v in ps.values()]
        print("subject acc: mean %.2f%% median %.2f%% sd %.2f%%" % (100*statistics.mean(accs), 100*statistics.median(accs), 100*statistics.stdev(accs)))
        raws = collections.Counter(r["raw"] for r in rows)
        print("top raw:", raws.most_common(10))
        non_single = [r for r in rows if len(r["raw"].strip()) != 1]
        print("non-single-letter raw count:", len(non_single), non_single[:5])
        # answer distribution balance
        gold = collections.Counter(r["gold"] for r in rows)
        print("gold dist:", dict(gold))
        # accuracy by gold letter
        bygold = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            bygold[r["gold"]][1] += 1
            bygold[r["gold"]][0] += int(r["ok"])
        print("acc by gold:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(bygold.items())})
        # answer dist by gold
        print("confusion (rows=gold, cols=pred):")
        cm = collections.Counter((r["gold"], r["pred"]) for r in rows)
        print("     " + "".join(f"{c:>6}" for c in "ABCD"))
        for g in "ABCD":
            print(f"  {g} " + "".join(f"{cm[(g,p)]:>6}" for p in "ABCD"))


if __name__ == "__main__":
    main()
