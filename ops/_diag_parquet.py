import json
import pathlib
import subprocess
import sys

import pyarrow.parquet as pq

ENDPOINT = "https://hf-mirror.com"
CASES = [
    ("open-web-math/open-web-math", "data"),
    ("HuggingFaceTB/smollm-corpus", "python-edu"),
]

for repo, prefix in CASES:
    out = subprocess.run(["curl", "-s", "--max-time", "60",
                          f"{ENDPOINT}/api/datasets/{repo}/tree/main/{prefix}"],
                         capture_output=True, text=True)
    try:
        items = json.loads(out.stdout)
    except json.JSONDecodeError:
        print(f"{repo}: 列文件失败 {out.stdout[:120]!r}")
        continue
    files = sorted([x for x in items if x.get("type") == "file" and x["path"].endswith(".parquet")],
                   key=lambda x: x["path"])
    if not files:
        print(f"{repo}: 没 parquet")
        continue
    f = files[0]
    dst = pathlib.Path("/root/autodl-tmp/_pq/_diag.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ENDPOINT}/datasets/{repo}/resolve/main/{f['path']}"
    print(f"\n{repo} · {f['path']} · 声明 {f['size']/1e6:.1f} MB")
    subprocess.run(["curl", "-sL", "--max-time", "600", "-o", str(dst), url])
    got = dst.stat().st_size if dst.is_file() else 0
    print(f"  实际下载 {got/1e6:.1f} MB")
    if got < 1e6:
        continue
    pf = pq.ParquetFile(dst)
    print("  列:", pf.schema_arrow.names[:12])
    batch = next(pf.iter_batches(batch_size=3))
    d = batch.to_pydict()
    for k, v in d.items():
        s = str(v[0])[:80]
        print(f"   {k}: len0={len(str(v[0]))} 例: {s!r}")
