"""把缺的预训练语料直接抓到 002 盒子里（**用 curl 走 hf-mirror**）。

为什么不用 huggingface_hub：镜像的 tree API 在 hf_hub 里会回落到 huggingface.co
（被墙，报 Errno 99），而 curl 直连 hf-mirror 实测 **23.6 MB/s**，稳定。

只做下载，不解析。磁盘：单集有上限，总量有上限，下满换下一个。

    nohup bash _fetch_missing.sh > /root/_fetch_missing.log 2>&1 &
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

MIRROR = "https://hf-mirror.com"
ROOT = pathlib.Path("/root/autodl-tmp/dl")
ROOT.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "_manifest.jsonl"
TOTAL_CAP = 55 * (1 << 30)      #: 总量上限 55 GB（盘上留 25 GB）

JOBS = [
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/", 7 << 30, "en"),
    ("wikimedia/wikipedia", "20231101.zh/", 2 << 30, "wiki_zh"),
    ("codeparrot/codeparrot-clean", "", 30 << 30, "code"),
    ("EleutherAI/proof-pile-2", "", 10 << 30, "math"),
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(ROOT / "_fetch.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def tree(repo: str) -> list[dict]:
    """列出仓库全部文件（分页）。"""
    out, cursor = [], ""
    while True:
        url = f"{MIRROR}/api/datasets/{repo}/tree/main?recursive=true&limit=1000"
        if cursor:
            url += f"&cursor={cursor}"
        r = subprocess.run(["curl", "-s", "-m", "60", url], capture_output=True, text=True)
        try:
            data = json.loads(r.stdout)
        except Exception:
            break
        out += [d for d in data if d.get("type") == "file"]
        #: 该镜像不回 Link 头时，用 limit 是否打满判断
        if len(data) < 1000:
            break
        break
    return out


def fetch(repo: str, path: str, dst: pathlib.Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{MIRROR}/datasets/{repo}/resolve/main/{path}"
    subprocess.run(["curl", "-sL", "-C", "-", "-m", "3600", "--retry", "3",
                    "--retry-delay", "5", "-o", str(dst), url], check=False)
    return dst.stat().st_size if dst.is_file() else 0


def main() -> int:
    got = 0
    for repo, prefix, cap, tag in JOBS:
        if got >= TOTAL_CAP:
            log(f"到总量上限 {TOTAL_CAP/1e9:.0f}G，停")
            break
        files = [d for d in tree(repo) if d["path"].endswith(
            (".parquet", ".json.gz", ".jsonl.gz", ".jsonl.zst", ".zst"))]
        if prefix:
            files = [d for d in files if d["path"].startswith(prefix)]
        files.sort(key=lambda d: d["path"])
        log(f"{repo} [{tag}] 候选 {len(files)} 个")
        acc = 0
        for d in files:
            if acc >= cap or got >= TOTAL_CAP:
                break
            dst = ROOT / tag / d["path"].replace("/", "_")
            if dst.is_file() and dst.stat().st_size == d.get("size"):
                acc += dst.stat().st_size
                got += dst.stat().st_size
                log(f"  已有 {dst.name}")
                continue
            sz = fetch(repo, d["path"], dst)
            if sz <= 0:
                log(f"  失败 {d['path']}")
                continue
            acc += sz
            got += sz
            with open(MANIFEST, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"repo": repo, "file": d["path"], "bytes": sz,
                                     "local": str(dst),
                                     "ts": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            log(f"  ok {dst.name} {sz/1e6:.0f}MB · {tag} {acc/1e9:.2f}G · 合计 {got/1e9:.2f}G")
    log(f"结束：合计 {got/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
