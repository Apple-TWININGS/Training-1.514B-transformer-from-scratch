# -*- coding: utf-8 -*-
"""下载公开图文对（2026-11-11 批准的包）

1) ALLaVA-Caption-LAION-4V：caption JSON（已下）+ image_chunks/images_0|1.zip（各 ~8.8 GB）
2) WebSight：10 个 train parquet 分片（图片内嵌，每个 ~430 MB）

只下载，不做处理；产物在 /root/autodl-tmp/vlm_data/raw/。
"""
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import HfApi, hf_hub_download      # noqa: E402

RAW = "/root/autodl-tmp/vlm_data/raw"
ALLava = "FreedomIntelligence/ALLaVA-4V"
WEBSIGHT = "HuggingFaceM4/WebSight"


def get(repo, fname, local_sub=""):
    t0 = time.time()
    try:
        p = hf_hub_download(repo, fname, repo_type="dataset",
                            local_dir=os.path.join(RAW, local_sub) if local_sub else RAW)
        print(f"  ✓ {fname}  {os.path.getsize(p)/2**30:.2f} GiB  {time.time()-t0:.0f}s", flush=True)
        return p
    except Exception as e:                       # noqa: BLE001
        print(f"  ✗ {fname}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None


def main():
    os.makedirs(RAW, exist_ok=True)
    print("== ALLaVA 图片分片 ==", flush=True)
    for i in (0, 1):
        get(ALLava, f"allava_laion/image_chunks/images_{i}.zip", "allava")

    print("== WebSight 分片（前 10 个） ==", flush=True)
    api = HfApi(endpoint="https://hf-mirror.com")
    try:
        info = api.dataset_info(WEBSIGHT, files_metadata=True)
        parqs = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
        print(f"  共 {len(parqs)} 个 parquet，取前 10 个", flush=True)
        for f in parqs[:10]:
            get(WEBSIGHT, f, "websight")
    except Exception as e:                       # noqa: BLE001
        print(f"  ✗ 列文件失败: {type(e).__name__}: {str(e)[:120]}", flush=True)

    print("== 磁盘 ==", flush=True)
    os.system("df -h /root/autodl-tmp | tail -1")


if __name__ == "__main__":
    raise SystemExit(main())
