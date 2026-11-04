"""核实用户列出的中文化学/地理数据集在 HF 上是否存在、多大、什么格式。

只查元数据（文件列表与大小），不下载数据本体。
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

CANDIDATES = [
    "di-zhang-fdu/chemvlm-sft-datasets",
    "openbmb/Ultra-FineWeb-L3",
    "openbmb/Ultra-FineWeb",
    "m-a-p/MTQ_CN",
    "Enderfga/GeoCQA",
    "pangihu/geo-cqa",
    "TangJing/geography_qa",
    "shibing624/ChemData",
]


def main():
    from huggingface_hub import HfApi
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    for repo in CANDIDATES:
        try:
            info = api.dataset_info(repo, files_metadata=True)
        except Exception as e:  # noqa: BLE001
            print(f"❌ {repo}: {type(e).__name__}")
            continue
        files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
        total = sum(s for _f, s in files)
        types = {}
        for f, _s in files:
            ext = "." + f.rsplit(".", 1)[-1] if "." in f else "?"
            types[ext] = types.get(ext, 0) + 1
        print(f"✅ {repo}")
        print(f"   文件 {len(files)} 个 · {total/1e6:.1f} MB · 类型 {dict(list(types.items())[:5])}")
        for f, s in sorted(files, key=lambda x: -x[1])[:4]:
            print(f"     {s/1e6:8.1f} MB  {f}")


if __name__ == "__main__":
    main()
