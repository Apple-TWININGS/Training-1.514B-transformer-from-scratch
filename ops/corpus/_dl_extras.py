# -*- coding: utf-8 -*-
"""下载中文高质量语料（HF 镜像）：百科 / 古典（哲学地理小说）/ 知乎问答 / 书籍。"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download

OUT = "/root/autodl-tmp/extras"
JOBS = [
    ("wikimedia/wikipedia", ["20231101.zh/*"], "wikipedia_zh"),
    ("wikimedia/wikisource", ["20231201.zh/*"], "wikisource_zh"),
    ("wangrui6/Zhihu-KOL", ["data/*"], "zhihu_kol"),
    ("liwu/MNBVC", ["book/*"], "mnbvc_book"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    for repo, pats, name in JOBS:
        dst = os.path.join(OUT, name)
        print(f"=== DOWNLOAD {repo} {pats} -> {dst}", flush=True)
        try:
            p = snapshot_download(repo_id=repo, repo_type="dataset",
                                  allow_patterns=pats, local_dir=dst, max_workers=8)
            n = sum(os.path.getsize(os.path.join(dp, f))
                    for dp, _, fs in os.walk(p) for f in fs)
            print(f"OK {repo} files_bytes={n/1e9:.2f}GB dir={p}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {repo} {type(e).__name__} {str(e)[:300]}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
