#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check how much the 10-story sample reuses training stories (title-specific).

For each generated story whose title appears in the V44 mix, collect every
training answer for that title and report:
  * rows with this title
  * best longest-common-substring length
  * fraction of the story's character 5-grams that occur in those answers
  * whether any full training answer is contained in the generated story
For fresh titles, report that there are no title-specific training rows.

Usage: python ops/eval/_stories10_overlap.py --stories <jsonl> \
           --mix /root/autodl-tmp/sft_v20_extra/v44_story_mix.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re


def lcs_len(a: str, b: str) -> int:
    """Longest common substring length (DP over the shorter string)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for ch in a:
        cur = [0] * (len(b) + 1)
        for j, c2 in enumerate(b, 1):
            if ch == c2:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", required=True)
    ap.add_argument("--mix", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    stories = [json.loads(l) for l in open(a.stories, encoding="utf-8") if l.strip()]
    titles = {r["title"] for r in stories}
    train: dict[str, list[str]] = {t: [] for t in titles}
    any_hits = {t: 0 for t in titles}
    for line in open(a.mix, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("tag", "")).startswith("replay"):
            continue
        pr = str(r.get("prompt", ""))
        ans = str(r.get("answer", ""))
        if not ans:
            continue
        for t in titles:
            if t in pr or t in ans:
                any_hits[t] += 1
            if t in pr:
                train[t].append(ans)
    out = []
    for r in stories:
        t = r["title"]
        ans = norm(str(r.get("story", "")))
        rows = train[t]
        sh = {ans[i:i + 5] for i in range(max(0, len(ans) - 4))}
        if rows:
            joined = "\n".join(norm(x) for x in rows)
            tr_sh = set()
            for x in rows:
                nx = norm(x)
                tr_sh.update(nx[i:i + 5] for i in range(max(0, len(nx) - 4)))
            overlap = len(sh & tr_sh) / max(1, len(sh))
            best_lcs = max((lcs_len(ans, norm(x)) for x in rows), default=0)
            contained = any(norm(x) and norm(x) in ans for x in rows)
        else:
            overlap = None
            best_lcs = 0
            contained = False
        rec = {
            "id": r["id"], "title": t, "kind": r.get("kind"),
            "gen_chars": len(ans),
            "training_rows_with_title_in_prompt": len(rows),
            "training_rows_any_text": any_hits[t],
            "best_lcs_chars": best_lcs,
            "train_answer_contained": contained,
            "fivegram_overlap": None if overlap is None else round(overlap, 4),
        }
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
