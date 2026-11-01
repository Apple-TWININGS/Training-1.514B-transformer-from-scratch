"""探 StackExchange 偏好数据集的物理布局：文件名里有没有 site，能不能只下 SO。

HF 上游有 762 个 parquet（19.67GB）。若按 site 分文件，就能只下
stackoverflow.com 那部分，省 80% 带宽；若混在一起就得全量扫一遍。
"""
from __future__ import annotations

import collections
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import HfApi  # noqa: E402

api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
for repo in ("HuggingFaceH4/stack-exchange-preferences",
             "koutch/stackoverflow_python"):
    print("=" * 60)
    print(repo)
    try:
        files = api.list_repo_files(repo, repo_type="dataset")
    except Exception as e:  # noqa: BLE001
        print("  列出失败:", type(e).__name__, e)
        continue
    pq = [f for f in files if f.endswith(".parquet")]
    print(f"  {len(files)} 个文件，其中 {len(pq)} parquet")
    print("  样例:", pq[:4])
    #: 文件名里的前缀分布（是否按 site 切分）
    pref = collections.Counter(os.path.basename(f).split("-")[0] for f in pq)
    print("  文件名首段分布:", pref.most_common(6))
    try:
        info = api.dataset_info(repo)
        print("  下载量:", getattr(info, "downloads", None), "· 点赞:", getattr(info, "likes", None))
    except Exception as e:  # noqa: BLE001
        print("  info 失败:", type(e).__name__)
