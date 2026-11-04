# -*- coding: utf-8 -*-
"""corpus-v17 = corpus-v16（73 profile，已洗过 5 轮）
              + skypile_worker（worker 4 片，开片已截到 state 边界）
              + math_web + math_web2（+ math_arxiv 稍后补）

规矩：
  - 全部硬链接，0 软链
  - manifest 逐 profile 记账，最后与磁盘逐字节对账
  - **不并入新的 math_numina**：v16 里已有一个同源的 math_numina，
    再并一次等于制造 3.8 亿 token 重复
  - 给 v16 来的 profile 打 `cleaned: true`（五轮闸已过）——增量去重时 R4 跳过它们
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

T = pathlib.Path("/root/autodl-tmp")
V16 = T / "corpus-v16"
OUT = T / "corpus-v17"
SKY = T / "skypile_worker"
ADD = T / "corpus-add-1026"

NEW = {
    "skypile_worker": [SKY / f"train-0000{i}.bin" for i in range(4)],
    "math_web": [ADD / "math_web" / "math_web.bin"],
    "math_web2": [ADD / "math_web2" / "math_web2.bin"],
}
OPTIONAL = {
    "math_arxiv": [ADD / "math_arxiv" / "math_arxiv.bin"],
}


def die(m):
    print("❌ " + m)
    sys.exit(1)


def link(src: pathlib.Path, dst: pathlib.Path):
    if not src.is_file():
        die(f"缺 {src}")
    if dst.exists():
        return
    os.link(src, dst)


def main():
    if OUT.exists():
        die("corpus-v17 已存在")
    OUT.mkdir()
    m16 = json.loads((V16 / "manifest.json").read_text(encoding="utf-8"))
    profiles = {}
    n = 0
    for name, info in sorted(m16["profiles"].items()):
        d = OUT / name
        d.mkdir()
        got = 0
        for s in info["shards"]:
            src = V16 / name / s["file"]
            link(src, d / s["file"])
            got += src.stat().st_size // 2
            n += 1
        if got != info["train_tokens"]:
            die(f"{name} 字节对不上 {got} vs {info['train_tokens']}")
        profiles[name] = dict(info)
        profiles[name]["cleaned"] = True
        profiles[name]["origin"] = info.get("origin", "corpus-v16")

    for prof, files in NEW.items():
        d = OUT / prof
        d.mkdir()
        tok = 0
        shards = []
        for p in files:
            link(p, d / p.name)
            t = p.stat().st_size // 2
            tok += t
            shards.append({"file": p.name, "tokens": t})
            n += 1
        profiles[prof] = {"train_tokens": tok, "shards": shards,
                          "origin": "worker skypile（4 片，开片已截到 state 边界）"
                          if prof == "skypile_worker" else "019 math topup",
                          "cleaned": False}

    for prof, files in OPTIONAL.items():
        if all(p.is_file() for p in files):
            d = OUT / prof
            d.mkdir()
            tok = 0
            shards = []
            for p in files:
                link(p, d / p.name)
                t = p.stat().st_size // 2
                tok += t
                shards.append({"file": p.name, "tokens": t})
                n += 1
            profiles[prof] = {"train_tokens": tok, "shards": shards,
                              "origin": "019 math topup", "cleaned": False}

    tot = sum(v["train_tokens"] for v in profiles.values())
    payload = {
        "eos": 1, "vocab_size": 65536,
        "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json",
        "corpus_version": "v17",
        "derived_from": "corpus-v16 + skypile_worker + math_web + math_web2 (+math_arxiv)",
        "profiles": profiles,
        "total_train_tokens": tot,
        "total_bytes": tot * 2,
        "note": ("v16 的 73 个 profile 已过五轮闸（cleaned=true）；新增 profile 待增量去重。"
                 "**未并入新的 math_numina**（与 v16 内同源，重复 ~3.8 亿 token）。"
                 "开放 shard 已截到 worker state 的 793,983,755 token 边界，末 token=EOS。"),
    }
    (OUT / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"v17: {len(profiles)} profile · {tot:,} token · {tot*2/2**30:.1f} GiB · {n} bin")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
