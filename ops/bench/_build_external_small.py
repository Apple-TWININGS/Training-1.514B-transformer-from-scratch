#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build fixed small external blind sets from OFFICIAL public benchmarks.

Sources (downloaded copies already used by earlier external audits):
  * CMMLU v1.0.1 (haonan-li/CMMLU), official `test` split, 67 subjects.
  * IFEval (Google Research instruction_following_eval), official 541 prompts.

No question text is rewritten or generated.  We only take a fixed, stratified
subset so the external check is quick; provenance and hashes are in the manifest.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import pathlib
import random
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "bench" / "external_small"
CMMLU_ZIP = ROOT / ".cache" / "external" / "cmmlu_v1_0_1.zip"
IFE_INPUT = ROOT / ".cache" / "external_ifeval_bbh" / "data" / "ifeval" / "input_data.jsonl"
SEED = 20261229


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cmmlu() -> list[dict]:
    rng = random.Random(SEED)
    z = zipfile.ZipFile(CMMLU_ZIP)
    subs = sorted(n.split("/")[-1][:-4] for n in z.namelist()
                  if n.startswith("test/") and n.endswith(".csv"))
    # 2 per subject + a third in 16 subjects = 150; every subject covered.
    extra = set(rng.sample(subs, 150 - 2 * len(subs)))
    rows = []
    for sub in subs:
        n = 3 if sub in extra else 2
        data = list(csv.DictReader(io.TextIOWrapper(
            z.open(f"test/{sub}.csv"), encoding="utf-8")))
        # keep official order and choose with a fixed per-subject RNG
        r = random.Random(f"{SEED}:{sub}")
        picks = sorted(r.sample(range(len(data)), n))
        for i in picks:
            d = data[i]
            rows.append({
                "id": f"cmmlu::{sub}::{i}",
                "subject": sub,
                "q": d["Question"],
                "A": d["A"], "B": d["B"], "C": d["C"], "D": d["D"],
                "answer": d["Answer"].strip().upper(),
                "source": "CMMLU v1.0.1 official test",
            })
    rng.shuffle(rows)
    return rows


def build_ifeval() -> list[dict]:
    rows = [json.loads(l) for l in IFE_INPUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(SEED)
    all_types = sorted({t for r in rows for t in r["instruction_id_list"]})
    order = list(range(len(rows)))
    rng.shuffle(order)
    selected: list[int] = []
    seen = set()
    # first make sure every official instruction type is represented (up to 6 each)
    for t in sorted(all_types, key=lambda x: sum(x in r["instruction_id_list"] for r in rows)):
        have = sum(1 for i in selected if t in rows[i]["instruction_id_list"])
        for i in order:
            if have >= 6:
                break
            if i not in seen and t in rows[i]["instruction_id_list"]:
                selected.append(i); seen.add(i); have += 1
    # fill to exactly 150 with a fixed random order
    for i in order:
        if len(selected) >= 150:
            break
        if i not in seen:
            selected.append(i); seen.add(i)
    selected = sorted(selected)
    out = []
    for i in selected:
        r = rows[i]
        out.append({
            "id": str(r["key"]), "key": r["key"], "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"],
            "source": "IFEval official 541",
        })
    return out



GSM_TEST = ROOT / ".cache" / "external" / "gsm8k_test.jsonl"
BFCL_SIMPLE = ROOT / ".cache" / "external_mbpp_bfcl" / "data" / "BFCL_v3_simple.json"


def build_gsm8k() -> list[dict]:
    rows = [json.loads(l) for l in GSM_TEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for i, r in enumerate(rows[:100]):
        out.append({"id": i, "question": r["question"], "answer": r["answer"],
                    "source": "GSM8K official test (first 100)"})
    return out


def build_bfcl_ids() -> list[str]:
    ids = []
    for l in BFCL_SIMPLE.read_text(encoding="utf-8").splitlines():
        if l.strip():
            ids.append(json.loads(l)["id"])
    return ids[:100]

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cm = build_cmmlu()
    ife = build_ifeval()
    gsm = build_gsm8k()
    bfcl_ids = build_bfcl_ids()
    assert len(cm) == 150 and len(ife) == 150 and len(gsm) == 100 and len(bfcl_ids) == 100
    assert len({r["id"] for r in cm}) == 150 and len({r["id"] for r in ife}) == 150
    (OUT / "cmmlu_150.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cm) + "\n", encoding="utf-8")
    (OUT / "ifeval_150.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ife) + "\n", encoding="utf-8")
    (OUT / "gsm8k_100.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gsm) + "\n", encoding="utf-8")
    (OUT / "bfcl_100_ids.json").write_text(json.dumps({"n": len(bfcl_ids), "ids": bfcl_ids,
        "source": "BFCL v3 simple official (first 100 of 400)"}, ensure_ascii=False, indent=1), encoding="utf-8")
    # coverage by official instruction type
    cov = collections.Counter(t for r in ife for t in r["instruction_id_list"])
    manifest = {
        "date": "2026-12-29",
        "note": "fixed external subsets; question text is official, not generated",
        "seed": SEED,
        "cmmlu": {"n": len(cm), "subjects": len({r["subject"] for r in cm}),
                  "source": "CMMLU v1.0.1 official test (67 subjects)",
                  "source_zip_sha256": sha256_file(CMMLU_ZIP),
                  "file": "cmmlu_150.jsonl"},
        "gsm8k": {"n": len(gsm), "source": "GSM8K official test, first 100",
                  "source_sha256": sha256_file(GSM_TEST), "file": "gsm8k_100.jsonl"},
        "bfcl": {"n": len(bfcl_ids), "source": "BFCL v3 simple official, first 100 of 400",
                 "source_sha256": sha256_file(BFCL_SIMPLE), "file": "bfcl_100_ids.json"},
        "ifeval": {"n": len(ife), "instruction_types": len(cov),
                   "coverage": dict(sorted(cov.items())),
                   "source": "IFEval official 541 prompts",
                   "source_sha256": sha256_file(IFE_INPUT),
                   "file": "ifeval_150.jsonl"},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[external_small] CMMLU", len(cm), "subjects", manifest["cmmlu"]["subjects"])
    print("[external_small] IFEval", len(ife), "types", len(cov))
    print(manifest["ifeval"]["coverage"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
