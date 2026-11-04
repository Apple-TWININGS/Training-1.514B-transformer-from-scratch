# -*- coding: utf-8 -*-
"""Probe public mirrors of 殆知阁 (Daizhige) ancient-text corpus.

Sources checked:
  * GitHub repo daizhige-org/daizhigev20   (maintained fork, fixed OCR/繁体转换 errors)
  * GitHub repo garychowcmu/daizhigev20    (original, unmaintained)
  * GitHub repo cangkutou/ancient-literature
  * HF datasets matching "daizhige"
For each repo: metadata (license / size / pushed_at) + recursive git tree to get
the exact number of files and total bytes. No content download.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

REPOS = ["daizhige-org/daizhigev20", "garychowcmu/daizhigev20",
         "cangkutou/ancient-literature"]
HF_SEARCH = ["daizhige", "古籍", "daizhige-org", "classical-chinese", "gudai"]


def gh(url: str) -> dict:
    return _net.fetch_json(url, min_interval=1.0, timeout=90,
                           headers={"Accept": "application/vnd.github+json"})


def main() -> None:
    out: dict = {"repos": {}, "hf": {}}

    for repo in REPOS:
        try:
            meta = gh(f"https://api.github.com/repos/{repo}")
            rec = {
                "full_name": meta.get("full_name"),
                "description": meta.get("description"),
                "size_kb": meta.get("size"),
                "license": (meta.get("license") or {}).get("spdx_id"),
                "default_branch": meta.get("default_branch"),
                "pushed_at": meta.get("pushed_at"),
                "created_at": meta.get("created_at"),
                "stars": meta.get("stargazers_count"),
                "archived": meta.get("archived"),
            }
            branch = meta.get("default_branch") or "master"
            tree = gh(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
            blobs = [t for t in tree.get("tree", []) if t.get("type") == "blob"]
            txt = [b for b in blobs if b["path"].lower().endswith(".txt")]
            rec.update({
                "tree_total_files": len(blobs),
                "tree_txt_files": len(txt),
                "tree_txt_bytes": sum(b.get("size", 0) for b in txt),
                "tree_all_bytes": sum(b.get("size", 0) for b in blobs),
                "tree_truncated": tree.get("truncated"),
                "top_dirs": {},
            })
            for b in txt:
                top = b["path"].split("/")[0] if "/" in b["path"] else "(root)"
                d = rec["top_dirs"].setdefault(top, {"files": 0, "bytes": 0})
                d["files"] += 1
                d["bytes"] += b.get("size", 0)
            out["repos"][repo] = rec
            print(f"{repo}: files={len(blobs)} txt={len(txt)} "
                  f"txt_bytes={rec['tree_txt_bytes']:,} license={rec['license']} "
                  f"truncated={tree.get('truncated')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{repo}: FAIL {type(exc).__name__} {exc}")
            out["repos"][repo] = {"error": f"{type(exc).__name__}: {exc}"}

    for q in HF_SEARCH:
        try:
            data = _net.fetch_json("https://huggingface.co/api/datasets?search="
                                   + urllib.parse.quote(q) + "&limit=30", timeout=60)
            out["hf"][q] = [{"id": d["id"], "downloads": d.get("downloads"),
                             "lastModified": d.get("lastModified"),
                             "tags": [t for t in d.get("tags", [])
                                      if t.startswith(("size_categories", "license"))]}
                            for d in data]
            print(f"HF search {q}: {[d['id'] for d in data][:8]}")
        except Exception as exc:  # noqa: BLE001
            print(f"HF search {q}: FAIL {exc}")

    # if a HF mirror exists, ask datasets-server for its measured size
    for cand in ("buddhist-nlp/daizhige",):
        try:
            size = _net.fetch_json(
                "https://datasets-server.huggingface.co/size?dataset="
                + urllib.parse.quote(cand), timeout=90)
            out["hf"][cand] = size
            print(cand, "rows:", size["size"]["config"]["num_rows"],
                  "bytes_parquet:", size["size"]["config"]["num_bytes_parquet_files"])
        except Exception as exc:  # noqa: BLE001
            print(cand, "size FAIL", exc)

    path = _net.save("daizhige.json", out)
    print("saved:", path)


if __name__ == "__main__":
    main()
