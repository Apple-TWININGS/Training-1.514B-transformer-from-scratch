# -*- coding: utf-8 -*-
"""On 051: download complete C-Eval val+dev parquet (all 52 subjects) via hf-mirror.

Writes /root/autodl-tmp/ceval/ceval-exam/<subject>/{val,dev}-00000-of-00001.parquet
       /root/autodl-tmp/ceval/subject_mapping.json
       /root/autodl-tmp/ceval/data_manifest.json
       /root/autodl-tmp/ceval/ceval_val_dev.zip   (for pulling back to local)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path("/root/autodl-tmp/ceval")
DATA = ROOT / "ceval-exam"
MIRROR = "https://hf-mirror.com/datasets/ceval/ceval-exam/resolve/main"
API = "https://hf-mirror.com/api/datasets/ceval/ceval-exam/tree/main?recursive=true"
MAPPING_URL = "https://raw.githubusercontent.com/SJTU-LIT/ceval/main/subject_mapping.json"
FALLBACK_API = "https://huggingface.co/api/datasets/ceval/ceval-exam/tree/main?recursive=true"


def get_bytes(url: str, tries: int = 6) -> bytes:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    tree = json.loads(get_bytes(API).decode("utf-8"))
    subjects = sorted({e["path"].split("/")[0] for e in tree if "/" in e["path"]})
    sizes = {e["path"]: e.get("size") for e in tree if "/" in e["path"]}
    print(f"[mirror] {len(subjects)} subject dirs, {len(tree)} files", flush=True)
    manifest = {"source": "hf:ceval/ceval-exam via hf-mirror.com",
                "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "subjects": {}}
    tot_val = tot_dev = 0
    for i, subj in enumerate(subjects, 1):
        d = DATA / subj
        d.mkdir(parents=True, exist_ok=True)
        info = {}
        for split in ("val", "dev"):
            rel = f"{subj}/{split}-00000-of-00001.parquet"
            path = d / f"{split}-00000-of-00001.parquet"
            if path.exists() and path.stat().st_size == sizes.get(rel):
                b = path.read_bytes()
            else:
                b = get_bytes(f"{MIRROR}/{rel}")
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
        print(f"[{i:2d}/{len(subjects)}] {subj:42s} val={info['val']['n']:3d} dev={info['dev']['n']}", flush=True)
    mapping_path = ROOT / "subject_mapping.json"
    if mapping_path.exists() and mapping_path.stat().st_size > 1000:
        mapping_bytes = mapping_path.read_bytes()
        print("[mapping] using pre-uploaded subject_mapping.json", flush=True)
    else:
        mapping_bytes = None
        last = None
        for url in (MAPPING_URL,
                    "https://hf-mirror.com/datasets/ceval/ceval-exam/resolve/main/subject_mapping.json"):
            try:
                mapping_bytes = get_bytes(url, tries=3)
                break
            except Exception as e:  # noqa: BLE001
                last = e
        if mapping_bytes is None:
            raise RuntimeError(f"subject_mapping fetch failed: {last}")
        mapping_path.write_bytes(mapping_bytes)
    mapping = json.loads(mapping_bytes.decode("utf-8"))
    missing = [s for s in subjects if s not in mapping]
    assert not missing, missing
    manifest["n_subjects"] = len(subjects)
    manifest["total_val"] = tot_val
    manifest["total_dev"] = tot_dev
    cats = {}
    for s in subjects:
        cat = mapping[s][2]
        c = cats.setdefault(cat, {"n_subjects": 0, "val": 0})
        c["n_subjects"] += 1
        c["val"] += manifest["subjects"][s]["val"]["n"]
        manifest["subjects"][s]["cn_name"] = mapping[s][1]
        manifest["subjects"][s]["en_name"] = mapping[s][0]
        manifest["subjects"][s]["category"] = cat
    manifest["categories"] = cats
    (ROOT / "data_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    # zip for pulling back
    zp = ROOT / "ceval_val_dev.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for s in subjects:
            for split in ("val", "dev"):
                p = DATA / s / f"{split}-00000-of-00001.parquet"
                z.write(p, f"ceval-exam/{s}/{p.name}")
        z.write(ROOT / "subject_mapping.json", "subject_mapping.json")
        z.write(ROOT / "data_manifest.json", "data_manifest.json")
    print(f"\nTOTAL val={tot_val} subjects={len(subjects)} dev={tot_dev}", flush=True)
    print("categories:", json.dumps(cats, ensure_ascii=False), flush=True)
    print(f"zip: {zp} {zp.stat().st_size} B", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
