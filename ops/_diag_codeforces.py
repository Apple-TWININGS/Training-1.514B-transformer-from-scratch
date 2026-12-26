import os
import json
import subprocess

import pyarrow.parquet as pq

ENDPOINT = "https://hf-mirror.com"
TOKEN = os.environ.get("HF_TOKEN", "")
AUTH = {"Authorization": f"Bearer {TOKEN}"}
REPO = "open-r1/codeforces-cots"
PREFIX = "solutions"


def list_files(prefix: str) -> list[dict]:
    import urllib.request
    req = urllib.request.Request(f"{ENDPOINT}/api/datasets/{REPO}/tree/main/{prefix}", headers=AUTH)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


items = list_files(PREFIX)
files = [x for x in items if x.get("type") == "file"][:3]
print("solutions 下文件：", [x["path"] for x in files])
if files:
    url = f"{ENDPOINT}/datasets/{REPO}/resolve/main/{files[0]['path']}"
    subprocess.run(["curl", "-sL", "-H", f"Authorization: Bearer {TOKEN}", "--max-time", "300",
                    "-o", "/tmp/cf.parquet", url])
    pf = pq.ParquetFile("/tmp/cf.parquet")
    print("列:", pf.schema_arrow.names[:12])
    b = next(pf.iter_batches(batch_size=5)).to_pydict()
    for k, v in b.items():
        print(f"  {k}: 例 {str(v[0])[:70]!r}")
