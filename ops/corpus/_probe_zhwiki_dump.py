# -*- coding: utf-8 -*-
"""Sizes of the official zh-wiki dumps, without downloading them.

  * /zhwiki/latest/dumpstatus.json  -> every file + size (measured, one request)
  * HEAD zhwiki-latest-pages-articles.xml.bz2 -> Content-Length cross-check
  * HEAD of the 20231101 snapshot matching the HF dataset `20231101.zh`

Runs with 2.5 s spacing and full on-disk caching.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

BASE = "https://dumps.wikimedia.org/zhwiki"
TARGETS = [
    ("20231101", "zhwiki-20231101-pages-articles.xml.bz2"),
    ("20231101", "zhwiki-20231101-pages-meta-current.xml.bz2"),
    ("20231101", "zhwiki-20231101-pages-articles-multistream.xml.bz2"),
    ("latest", "zhwiki-latest-pages-articles.xml.bz2"),
    ("latest", "zhwiki-latest-pages-articles-multistream.xml.bz2"),
]


def main() -> None:
    out: dict = {"dumps": {}, "heads": {}}

    for stamp in ("20231101", "latest"):
        url = f"{BASE}/{stamp}/dumpstatus.json"
        try:
            data = _net.fetch_json(url, min_interval=2.5, timeout=120)
            jobs = data.get("jobs", {})
            picked = {}
            for job, meta in jobs.items():
                if job in ("articlesdump", "metacurrentdump", "articlesmultistreamdump"):
                    files = meta.get("files", {})
                    picked[job] = {
                        name: {"size": (info or {}).get("size"),
                               "sha1": (info or {}).get("sha1"),
                               "mtime": (info or {}).get("mtime")}
                        for name, info in files.items() if name.endswith(".xml.bz2")
                    }
            out["dumps"][stamp] = {
                "version": data.get("version"),
                "xml_complete": data.get("xml_complete"),
                "xml_bz2_size_total": sum(
                    i["size"] for job in picked.values() for i in job.values()
                    if i.get("size")),
                "jobs": picked,
            }
            print(f"{stamp}: xml_complete={data.get('xml_complete')} "
                  f"xml.bz2 total={out['dumps'][stamp]['xml_bz2_size_total']:,} B")
        except Exception as exc:  # noqa: BLE001
            print(f"{stamp} dumpstatus FAIL {type(exc).__name__} {exc}")
            out["dumps"][stamp] = {"error": str(exc)}

    for stamp, name in TARGETS:
        url = f"{BASE}/{stamp}/{name}"
        info = _net.head(url, min_interval=2.5)
        out["heads"][f"{stamp}/{name}"] = info
        length = info.get("length")
        print(f"HEAD {stamp}/{name}: status={info.get('status')} "
              f"length={length} GB={round(int(length) / 1e9, 3) if length else None}")

    path = _net.save("zhwiki_dumps.json", out)
    print("saved:", path)
    print(json.dumps(out["dumps"], ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
