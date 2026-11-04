#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""002 上：核对 v21 新增 profile（书/哲学）+ 生成 corpus-v21 的 manifest。

为什么单独一个 manifest
----------------------
`corpus-v20/manifest.json` 是 v20 的底本清单，**不动它**。v21 是"视图"：
    v20 的 78 个 profile 按 `v21_quota.json` 的配额与掩码取子集，
    再加上 v21 新出现的两个 profile（guten_books / guten_phil）。
这个脚本只做后者 + 把两边拼成一份清单，供训练端 `_shard_stream.py` 读取。

用法（002 上）：
    /root/miniconda3/bin/python /root/_v21_finalize.py
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path("/root/autodl-tmp")
V20 = ROOT / "corpus-v20" / "manifest.json"
NEW = ROOT / "corpus-v21"
OUT = NEW / "manifest.json"

#: 本地算出、上传后要逐字节核对的期望大小
EXPECT = {
    "guten_books/guten_books-000.bin": 800_000_000 * 2,   # 400M token
    "guten_phil/guten_phil-000.bin": 107_704_103 * 2,
}


def main() -> int:
    v20 = json.loads(V20.read_text(encoding="utf-8"))
    profiles: dict[str, dict] = {}
    for name, info in v20["profiles"].items():
        profiles[name] = {
            "origin": "corpus-v20",
            "train_tokens": info.get("train_tokens", 0),
            "masked_by": "v21_masks" if (pathlib.Path("/root/v21/masks") / name).is_dir() else None,
        }

    added = []
    for sub in sorted(p for p in NEW.iterdir() if p.is_dir()):
        st = sub / "state.json"
        if not st.is_file():
            print(f"  跳过 {sub.name}（还没 state.json，可能还在传）")
            continue
        s = json.loads(st.read_text(encoding="utf-8"))
        got_bytes = sum((sub / sh["file"]).stat().st_size for sh in s["shards"]
                        if (sub / sh["file"]).is_file())
        want_bytes = s["tokens"] * 2
        ok = got_bytes == want_bytes
        profiles[sub.name] = {
            "origin": "corpus-v21-new",
            "train_tokens": s["tokens"],
            "docs": s.get("docs"),
            "shards": [sh["file"] for sh in s["shards"]],
            "bytes_ok": ok,
            "note": f"{s.get('note', '')}｜源 {s.get('source_dirs')}",
        }
        added.append((sub.name, s["tokens"], got_bytes, want_bytes, ok))

    NEW.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "corpus_version": "v21-view",
        "based_on": "corpus-v20",
        "eos": v20.get("eos", 1),
        "vocab_size": v20.get("vocab_size"),
        "tokenizer": v20.get("tokenizer"),
        "quota": json.loads((pathlib.Path("/root/v21/v21_quota.json")).read_text(encoding="utf-8"))
        if pathlib.Path("/root/v21/v21_quota.json").is_file() else None,
        "profiles": profiles,
        "total_train_tokens_v20": v20.get("total_train_tokens"),
        "note": "v21 不物理拷贝 v20：按 v21/v21_quota.json 的桶配额 + v21/masks/<profile>/keep.npy "
                "从 v20 分片抽样，另加本目录下的新 profile",
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"manifest 写好：{OUT}")
    for name, tok, got, want, ok in added:
        print(f"  {name:<14} {tok:>15,} token · 字节 {'一致' if ok else f'不一致 {got:,}/{want:,}'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
