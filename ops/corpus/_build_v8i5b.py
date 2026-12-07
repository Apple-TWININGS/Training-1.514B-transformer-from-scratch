# -*- coding: utf-8 -*-
"""Assemble corpus-v2-full-v8i5b = v8i5 with new_behavior/table_rag replaced by extra-cleaned bins."""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="v8i5 dir")
    ap.add_argument("--cleaned", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = pathlib.Path(a.base)
    cleaned = pathlib.Path(a.cleaned)
    out = pathlib.Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    replaced = {}
    for bucket_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        b = bucket_dir.name
        dst = out / b
        dst.mkdir()
        cdir = cleaned / b
        cbin = sorted(cdir.glob("*.bin")) if cdir.is_dir() else []
        if cbin:
            for f in cbin:
                (dst / f.name).symlink_to(f)
            replaced[b] = [f.name for f in cbin]
        else:
            for f in sorted(bucket_dir.iterdir()):
                (dst / f.name).symlink_to(f.resolve())
    for b, files in replaced.items():
        prof = manifest.get("profiles", {}).get(b)
        if prof is None:
            continue
        prof["shards"] = [{"file": fn, "tokens": (out / b / fn).stat().st_size // 2} for fn in files]
    manifest["corpus_version"] = "v2-full-v8i5b-20261208"
    manifest["notes"] = manifest.get("notes", "") + " v8i5b: extra dedup for new_behavior/table_rag."
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("built", out, "replaced", json.dumps({k: len(v) for k, v in replaced.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
