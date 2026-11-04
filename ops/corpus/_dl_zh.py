#!/usr/bin/env python
"""在盒子上**只下载** `chinese-fineweb-edu-v2` 的 parquet 分片（不去重、不切 token）。

## 为什么只下载

  · 下载只占**网络和磁盘**，2 GB 内存够用 ⇒ **无卡模式就能做，免费**
  · 去重/清洗要内存和 CPU 密集循环 ⇒ 等有卡模式（那时内存不限制）
  · 分两步还能**先看下载到什么**，再决定去重参数

## 为什么用 hf-mirror

国内直连 huggingface.co 往往不通；`hf-mirror.com` 实测 HTTP/2 200 可用。
设 `HF_ENDPOINT=https://hf-mirror.com` 后 `huggingface_hub` 全部走镜像。

## 下载多少

`--files N` 控制。按之前实测 **每片约 0.271B token / 484 MB**，
补 4.5B token 需要 **约 17 片**（≈8 GB 压缩后）。先下 20 片留余量。

## 产出

    /root/autodl-tmp/zh-raw/data/*.parquet
    /root/autodl-tmp/zh-raw/_download.log
    /root/autodl-tmp/zh-raw/_manifest.json   （记下下到哪些文件、各多少字节）
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="opencsg/chinese-fineweb-edu-v2")
    ap.add_argument("--files", type=int, default=20)
    ap.add_argument("--start", type=int, default=0, help="从第几片开始（跳过已下的）")
    ap.add_argument("--out", default="/root/autodl-tmp/zh-raw")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    data.mkdir(exist_ok=True)

    from huggingface_hub import HfApi, hf_hub_download

    say(f"镜像 {os.environ['HF_ENDPOINT']} · 仓库 {a.repo}")
    api = HfApi()
    try:
        files = api.list_repo_files(a.repo, repo_type="dataset")
    except Exception as e:  # noqa: BLE001
        say(f"✗ 列文件失败：{type(e).__name__}: {e}")
        return 2
    parqs = sorted(f for f in files if f.endswith(".parquet"))
    say(f"仓库里 {len(parqs)} 个 parquet · 本批要 {a.files} 个（从第 {a.start} 个起）")
    if not parqs:
        say("✗ 没有 parquet")
        return 3

    total = 0
    done = []
    t0 = time.time()
    for i, f in enumerate(parqs[a.start:a.start + a.files], a.start):
        #: 断点续传：文件已在就跳过
        local = data / pathlib.Path(f).name
        if local.is_file() and local.stat().st_size > 1024:
            sz = local.stat().st_size
            total += sz
            done.append({"file": f, "bytes": sz, "skipped": True})
            say(f"  [{i}] ⏭ {local.name} 已有 {sz/2**20:.0f} MB")
            continue
        t1 = time.time()
        try:
            p = hf_hub_download(repo_id=a.repo, filename=f, repo_type="dataset",
                                local_dir=str(out))
        except Exception as e:  # noqa: BLE001
            say(f"  [{i}] ✗ {f}: {type(e).__name__}: {str(e)[:100]}")
            continue
        #: hf_hub_download 的 local_dir 会保留 data/ 子目录结构
        src = pathlib.Path(p)
        if src.resolve() != local.resolve():
            try:
                if src.is_file() and not local.exists():
                    os.replace(src, local)
            except OSError:
                pass
        sz = local.stat().st_size if local.is_file() else src.stat().st_size
        el = time.time() - t1
        total += sz
        done.append({"file": f, "bytes": sz, "secs": round(el, 1)})
        say(f"  [{i}] ✓ {local.name} {sz/2**20:.0f} MB · {el:.0f}s "
            f"({sz/2**20/max(el,1):.1f} MB/s) · 累计 {total/2**30:.2f} GB")
        #: 每片记一次账，中断了也知道下到哪
        (out / "_manifest.json").write_text(json.dumps(
            {"repo": a.repo, "files": done, "total_bytes": total,
             "endpoint": os.environ["HF_ENDPOINT"]}, ensure_ascii=False, indent=1),
            encoding="utf-8")

    el = time.time() - t0
    say("=" * 66)
    say(f"完成 {len(done)} 片 · **{total/2**30:.2f} GB** · {el/60:.1f} 分 "
        f"· {total/2**20/max(el,1):.2f} MB/s 平均")
    say(f"→ {data}")
    say("⚠️ 下一步（**等有卡模式**）：清洗 + 去重 + tokenize，2 GB 内存做不了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
