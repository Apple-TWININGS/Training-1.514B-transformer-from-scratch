#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Select the better of two greedy story passes per title, using the LLM judge.

Base pass: original prompt; guide pass: original + completeness/length guide.
Selection key (higher better): overall, story, fluency, instruction.  Empty
stories are never selected if the other pass is non-empty.
"""
from __future__ import annotations

import argparse
import json
import pathlib


def load_scores(p):
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    return {r["id"]: r for r in d.get("items", []) if r.get("score") is not None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--guide", required=True)
    ap.add_argument("--judge-base", required=True)
    ap.add_argument("--judge-guide", required=True)
    ap.add_argument("--out-stories", required=True)
    ap.add_argument("--out-judge", required=True)
    ap.add_argument("--out-candidates", required=True)
    a = ap.parse_args()
    base = [json.loads(l) for l in open(a.base, encoding="utf-8") if l.strip()]
    guide = [json.loads(l) for l in open(a.guide, encoding="utf-8") if l.strip()]
    jb, jg = load_scores(a.judge_base), load_scores(a.judge_guide)
    bmap = {f"story:{r['id']}": r for r in base}
    gmap = {f"story:{r['id']}": r for r in guide}
    selected = []
    selected_judge = []
    comparison = []
    for i in range(1, 11):
        k = f"story:{i}"
        b, g = bmap[k], gmap[k]
        sb, sg = jb[k]["score"], jg[k]["score"]
        bk = (len(b.get("story", "").strip()) > 0, sb["overall"], sb["story"], sb["fluency"], sb["instruction"])
        gk = (len(g.get("story", "").strip()) > 0, sg["overall"], sg["story"], sg["fluency"], sg["instruction"])
        use_guide = gk > bk
        chosen, score = (g, sg) if use_guide else (b, sb)
        rec = dict(chosen)
        rec["id"] = i
        rec["chosen_from"] = "guide" if use_guide else "base"
        selected.append(rec)
        selected_judge.append({"id": k, "score": score, "source": rec["chosen_from"]})
        comparison.append({"id": i, "title": rec["title"], "base": sb, "guide": sg,
                           "chosen": rec["chosen_from"], "chars": rec["chars"]})
        print(f"{i:2d} 《{rec['title']}》 base={sb['overall']} guide={sg['overall']} -> {rec['chosen_from']}")
    pathlib.Path(a.out_stories).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8")
    pathlib.Path(a.out_judge).write_text(json.dumps(
        {"name": "v44a_stories10_selected", "n": len(selected), "items": selected_judge},
        ensure_ascii=False, indent=1), encoding="utf-8")
    pathlib.Path(a.out_candidates).write_text(json.dumps(comparison, ensure_ascii=False, indent=1), encoding="utf-8")
    def avg(bucket, key):
        xs = [c[bucket][key] for c in comparison if c[bucket] is not None]
        return round(sum(xs) / max(1, len(xs)), 2)
    print("base mean", {k: avg("base", k) for k in ("fluency", "story", "instruction", "overall")})
    print("guide mean", {k: avg("guide", k) for k in ("fluency", "story", "instruction", "overall")})
    print("selected", sum(1 for c in comparison if c["chosen"] == "guide"), "guide,", sum(1 for c in comparison if c["chosen"] == "base"), "base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
