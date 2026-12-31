# -*- coding: utf-8 -*-
"""Download the complete C-Eval val (52 subjects) + dev (5-shot demos) split.

Source: HF `ceval/ceval-exam` (val-00000-of-00001.parquet / dev-... per subject).
Also fetches the official `subject_mapping.json` (Chinese subject name + category)
from the C-Eval GitHub repo.

Writes to: metrics/ceval_v16_20261221/data/<subject>/{val,dev}-00000-of-00001.parquet
           metrics/ceval_v16_20261221/subject_mapping.json
           metrics/ceval_v16_20261221/data_manifest.json
Usage: python ops/eval/_ceval_fetch.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "metrics" / "ceval_v16_20261221"
DATA = OUT / "data"
HF_API = "https://huggingface.co/api/datasets/ceval/ceval-exam/tree/main?recursive=true"
HF_RESOLVE = "https://huggingface.co/datasets/ceval/ceval-exam/resolve/main"
MAPPING_URL = "https://raw.githubusercontent.com/SJTU-LIT/ceval/main/subject_mapping.json"


def get_bytes(url: str, tries: int = 4) -> bytes:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    tree = json.loads(get_bytes(HF_API).decode("utf-8"))
    subjects = sorted({e["path"].split("/")[0] for e in tree if "/" in e["path"]})
    print(f"[hf] {len(subjects)} subject directories")
    sizes = {e["path"]: e.get("size") for e in tree if "/" in e["path"]}
    manifest = {"source": "hf:ceval/ceval-exam", "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "hf_tree_files": len(tree), "subjects": {}}
    tot_val = tot_dev = 0
    for i, subj in enumerate(subjects, 1):
        d = DATA / subj
        d.mkdir(parents=True, exist_ok=True)
        info = {}
        for split in ("val", "dev"):
            rel = f"{subj}/{split}-00000-of-00001.parquet"
            url = f"{HF_RESOLVE}/{rel}"
            path = d / f"{split}-00000-of-00001.parquet"
            if path.exists() and path.stat().st_size == sizes.get(rel):
                b = path.read_bytes()
            else:
                b = get_bytes(url)
                path.write_bytes(b)
            assert len(b) == sizes[rel], (rel, len(b), sizes[rel])
            df = pd.read_parquet(path)
            n = len(df)
            if split == "val":
                tot_val += n
            else:
                tot_dev += n
            ans = sorted(set(str(x).strip().upper() for x in df["answer"]))
            info[split] = {"n": int(n), "bytes": len(b), "sha256": sha256(b), "answers": ans}
            info[f"{split}_columns"] = list(df.columns)
        assert info["val"]["answers"] == ["A", "B", "C", "D"], (subj, info["val"]["answers"])
        assert info["dev"]["n"] == 5, (subj, info["dev"]["n"])
        manifest["subjects"][subj] = info
        print(f"[{i:2d}/{len(subjects)}] {subj:42s} val={info['val']['n']:3d} dev={info['dev']['n']}")
    mapping_bytes = get_bytes(MAPPING_URL)
    (OUT / "subject_mapping.json").write_bytes(mapping_bytes)
    mapping = json.loads(mapping_bytes.decode("utf-8"))
    missing = [s for s in subjects if s not in mapping]
    assert not missing, missing
    manifest["n_subjects"] = len(subjects)
    manifest["total_val"] = tot_val
    manifest["total_dev"] = tot_dev
    manifest["categories"] = {}
    for s in subjects:
        cat = mapping[s][2]
        manifest["categories"].setdefault(cat, {"n": 0})
        manifest["categories"][cat]["n"] += 1
        manifest["categories"][cat].setdefault("val", 0)
        manifest["categories"][cat]["val"] += manifest["subjects"][s]["val"]["n"]
    (OUT / "data_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nTOTAL val={tot_val} ({len(subjects)} subjects) · dev={tot_dev}")
    print("categories:", json.dumps(manifest["categories"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
