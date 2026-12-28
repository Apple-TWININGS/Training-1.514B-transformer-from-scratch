#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Small held-out "expert subject" suite (docs/bench/expert_suite_v23.jsonl).

76 freshly authored items (never used in training):
  reasoning 40: arithmetic 12 (6 kinds), math word problems 10, CS408 MCQ 10,
                math/physics concepts 8
  english   36: vocabulary MCQ 10, grammar MCQ 10, English QA 8,
                EN->ZH translation 4, ZH->EN translation 4

Scoring is automatic and intentionally simple:
  numeric      - last number in the answer, numeric-equivalence match
  mcq          - option letter A-D extracted from the answer
  short        - all must_include keyword groups present (alternatives split by |)
  translation  - all must_include keyword groups present, no must_not present

It is a *diagnostic* suite (8-10 items per skill); raw generations are kept for
manual review. The same prompts/decoding convention as the 610 board
(``问：{q}\\n答：``) is used.

Usage:
    python ops/eval/_eval_expert_suite.py \
        --ckpt <CKPT_DIR>/experts_v23/reasoning_mlp.pt \
        --tok <CKPT_DIR>/tokenizer65k/tokenizer.json \
        --data docs/bench/expert_suite_v23.jsonl \
        --out <CKPT_DIR>/eval/v23_reasoning_suite.json --name v23_reasoning
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import re
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ops/eval"))

from tokenizers import Tokenizer  # noqa: E402

spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

MAX_NEW = {"numeric": 160, "mcq": 64, "short": 160, "translation": 224,
           "open": 320, "tool": 128}


def norm_num(s: str) -> str:
    t = str(s).strip().replace(",", "").replace("，", "")
    if "答案" in t:
        t = t.split("答案")[-1]
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", t)
    if not nums and "答案" in str(s):
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", str(s))
    return nums[-1] if nums else ""


def same_number(got: str, gold: str) -> bool:
    if got == gold:
        return True
    try:
        return abs(float(got) - float(gold)) < 1e-9
    except Exception:
        return False


def extract_mcq(text: str) -> str:
    t = str(text or "").strip()
    for pat in (r"答案[是为：:\s]*([A-D])(?![A-Za-z])",
                r"正确(?:答案|选项)[是为：:\s]*([A-D])(?![A-Za-z])",
                r"(?:选项|应选|选择|选)\s*[:：]?\s*([A-D])(?![A-Za-z])"):
        m = re.findall(pat, t)
        if m:
            return m[0].upper()
    m = re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", t)
    return m[0].upper() if m else ""


def check_groups(text: str, groups: list[str] | None) -> tuple[bool, list[str]]:
    t = str(text or "").lower()
    missing = []
    for grp in groups or []:
        alts = [a.strip().lower() for a in grp.split("|") if a.strip()]
        if not any(a in t for a in alts):
            missing.append(grp)
    return (not missing), missing


def score_item(it: dict, raw: str) -> tuple[bool, str, str]:
    typ = it["type"]
    if typ == "numeric":
        got = norm_num(raw)
        ok = bool(got) and same_number(got, it["answer"])
        return ok, got, ("missing" if not got else "")
    if typ == "mcq":
        got = extract_mcq(raw)
        ok = got == str(it["answer"]).upper()
        return ok, got, ("no_letter" if not got else "")
    if typ == "short":
        ok, missing = check_groups(raw, it.get("must_include"))
        return ok, ("ok" if ok else "missing:" + ",".join(missing)), ",".join(missing)
    if typ == "translation":
        ok, missing = check_groups(raw, it.get("must_include"))
        bad = [x for x in (it.get("must_not") or []) if x.lower() in raw.lower()]
        return (ok and not bad), ("ok" if ok and not bad else "missing:" + ",".join(missing)), ",".join(missing + bad)
    if typ == "open":
        t = str(raw or "")
        ok, missing = check_groups(t, it.get("must_include"))
        bad = [x for x in (it.get("must_not") or []) if x.lower() in t.lower()]
        n = len(t.strip())
        lo = int(it.get("min_chars") or 0)
        hi = int(it.get("max_chars") or 10 ** 9)
        good = ok and not bad and lo <= n <= hi
        return good, f"len={n}", ("" if good else f"len={n};missing={missing};bad={bad}")
    if typ == "tool":
        obj = None
        # Robustly scan all top-level JSON values: models sometimes emit two
        # JSON calls in one answer; the greedy regex used before joined them
        # into invalid JSON ("no_json").  Grade the first tool-call object.
        text = str(raw or "")
        dec = json.JSONDecoder()
        objs = []
        i = 0
        while True:
            j = text.find("{", i)
            if j < 0:
                break
            try:
                o, end = dec.raw_decode(text[j:])
                objs.append(o)
                i = j + end
            except Exception:
                i = j + 1
        for o in objs:
            if isinstance(o, dict) and (o.get("tool") or o.get("name") or isinstance(o.get("args"), dict)
                                        or isinstance(o.get("arguments"), dict)):
                obj = o
                break
        if not isinstance(obj, dict):
            return False, "no_json", "no_json"
        name = str(obj.get("tool") or obj.get("name") or "").strip()
        args = obj.get("args")
        if not isinstance(args, dict):
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
        args_text = json.dumps(args, ensure_ascii=False)
        ok2, missing = check_groups(args_text, it.get("must_include"))
        bad = [x for x in (it.get("must_not") or []) if x.lower() in args_text.lower()]
        name_ok = name == str(it.get("answer", "")).strip()
        good = name_ok and ok2 and not bad
        return good, name, ("" if good else f"name={name};missing={missing};bad={bad}")
    raise ValueError(f"unknown type {typ}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--data", default=str(REPO / "docs/bench/expert_suite_v23.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--max-new", type=int, default=0, help="override per-type generation limit")
    ap.add_argument("--subject", default="", help="only this subject (reasoning|english)")
    ap.add_argument("--ban", type=int, default=3, help="n-gram repeat ban (3 keeps parity with earlier runs)")
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    if a.subject:
        items = [x for x in items if x["subject"] == a.subject]
    tok = Tokenizer.from_file(a.tok)
    model = ev.build(a.ckpt)
    ok_n = 0
    by_skill: dict[str, list[int]] = {}
    by_subject: dict[str, list[int]] = {}
    recs = []
    for i, it in enumerate(items, 1):
        prompt = f"问：{it['q']}\n答："
        mn = a.max_new or MAX_NEW.get(it["type"], 160)
        raw = ev.gen(model, tok, prompt, max_new=mn, ban=a.ban)
        ok, got, note = score_item(it, raw)
        ok_n += int(ok)
        by_skill.setdefault(it["skill"], [0, 0])
        by_skill[it["skill"]][0] += int(ok)
        by_skill[it["skill"]][1] += 1
        by_subject.setdefault(it["subject"], [0, 0])
        by_subject[it["subject"]][0] += int(ok)
        by_subject[it["subject"]][1] += 1
        recs.append({"i": i, "id": it["id"], "subject": it["subject"], "skill": it["skill"],
                     "type": it["type"], "q": it["q"], "answer": it["answer"],
                     "must_include": it.get("must_include"), "raw": raw[:600],
                     "got": got, "ok": ok, "note": note})
        print(f"[{i}/{len(items)}] {it['id']} {it['skill']} {'OK' if ok else 'x'}", flush=True)
    out = {"name": a.name, "n": len(items), "ok": ok_n, "rate": ok_n / max(1, len(items)),
           "by_subject": {k: {"ok": v[0], "n": v[1], "rate": v[0] / max(1, v[1])}
                          for k, v in by_subject.items()},
           "by_skill": {k: {"ok": v[0], "n": v[1], "rate": v[0] / max(1, v[1])}
                        for k, v in sorted(by_skill.items())},
           "records": recs}
    op = pathlib.Path(a.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{a.name}: expert suite {ok_n}/{len(items)} = {ok_n / max(1, len(items)) * 100:.1f}%", flush=True)
    for k, v in sorted(by_skill.items()):
        print(f"  {k:16s} {v[0]:3d}/{v[1]:3d} = {v[0] / max(1, v[1]) * 100:5.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
