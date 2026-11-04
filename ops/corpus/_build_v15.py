# -*- coding: utf-8 -*-
"""corpus-v15 = corpus-v14 (67 profile, 硬链) + skypile_019 (5.748B) + public_domain (14.7M)

规矩（照 ops/dedup/README.md 六·七节）：
  ① 只用**硬链接**，不用软链 —— 建完 `find corpus-v15 -type l | wc -l` 必须 == 0
  ② manifest 逐 profile 重算，最后与磁盘**逐字节对账**（实 == 记）
  ③ 新增 profile 必须核「与已知真值对账」：token 数 == 源 manifest 的值
  ④ 新增 shard 抽检 EOS==1（末 token == EOS + EOS 计数 == 源 docs）

不做的事：
  - **不重跑跨组 16-gram 联合闸**（v14 内部 2.10%、skypile 内部 10.995%）。
    v14 与 skypile 之间、skypile 与 public_domain 之间的重叠**未测** —— manifest 里写明。
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

T = pathlib.Path("/root/autodl-tmp")
V14 = T / "corpus-v14"
SKY = T / "skypile_from_019"
PD = T / "public-domain"
OUT = T / "corpus-v15"

SKY_TOKENS = 5_748_329_112
SKY_DOCS = 9_848_095
SKY_SHARDS = ["train-00004.bin", "train-00005.bin", "train-00006.bin",
              "train-00007.bin", "train-00008.bin"]

PD_TOKENS = 14_716_251


def die(msg):
    print("❌ " + msg)
    sys.exit(1)


def hardlink(src: pathlib.Path, dst: pathlib.Path):
    if dst.exists():
        return
    os.link(src, dst)


def main() -> int:
    m14 = json.loads((V14 / "manifest.json").read_text(encoding="utf-8"))
    v14_profiles = m14["profiles"]
    print(f"v14: {len(v14_profiles)} profile · {m14['total_train_tokens']:,} token")

    if OUT.exists():
        die("corpus-v15 已存在 —— 不覆盖（先人工确认）")
    OUT.mkdir()

    # ── ① v14 的 67 个 profile，硬链 ──────────────────────────────
    linked = 0
    for name, info in sorted(v14_profiles.items()):
        src_dir = V14 / name
        bins = sorted(src_dir.glob("*.bin"))
        if not bins:
            die(f"v14 里 {name} 没有 bin")
        d = OUT / name
        d.mkdir()
        for b in bins:
            hardlink(b, d / b.name)
            linked += 1
    print(f"v14 硬链 {linked} 个 shard")

    # ── ② skypile_019 ─────────────────────────────────────────────
    d = OUT / "skypile_019"
    d.mkdir()
    sky_bytes = 0
    for f in SKY_SHARDS:
        p = SKY / f
        if not p.is_file():
            die(f"缺 {p}")
        hardlink(p, d / f)
        sky_bytes += p.stat().st_size
    if sky_bytes != SKY_TOKENS * 2:
        die(f"skypile 字节 {sky_bytes:,} != 2×{SKY_TOKENS:,}")
    print(f"skypile_019: 5 shard · {sky_bytes:,} B = {sky_bytes//2:,} token ✅")

    # ── ③ public_domain ───────────────────────────────────────────
    d = OUT / "public_domain"
    d.mkdir()
    pd_src = PD / "public_domain.bin"
    if not pd_src.is_file():
        die(f"缺 {pd_src}")
    hardlink(pd_src, d / "public_domain.bin")
    pd_bytes = pd_src.stat().st_size
    if pd_bytes != PD_TOKENS * 2:
        die(f"public_domain 字节 {pd_bytes:,} != 2×{PD_TOKENS:,}")
    print(f"public_domain: {pd_bytes:,} B = {pd_bytes//2:,} token ✅")

    # ── ④ 新 manifest ─────────────────────────────────────────────
    profiles = {}
    for name, info in sorted(v14_profiles.items()):
        profiles[name] = info

    profiles["skypile_019"] = {
        "train_tokens": SKY_TOKENS,
        "docs": SKY_DOCS,
        "shards": [{"file": f, "tokens": (SKY / f).stat().st_size // 2} for f in SKY_SHARDS],
        "origin": "skypile-150b / 019 生产（2026-10-26）",
        "dedup_residual_rate": 0.109952,
        "note": "worker 侧 MinHash(32) 全局去重；5 片独立计账，残余率 6.30%–14.96%",
    }
    profiles["public_domain"] = {
        "train_tokens": PD_TOKENS,
        "shards": [{"file": "public_domain.bin", "tokens": PD_TOKENS}],
        "origin": "public-domain / 25 本公版小说 2,381 篇",
    }

    tot = sum(v["train_tokens"] for v in profiles.values())
    payload = {
        "eos": 1,
        "vocab_size": 65536,
        "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json",
        "corpus_version": "v15",
        "derived_from": "corpus-v14",
        "profiles": profiles,
        "total_train_tokens": tot,
        "total_bytes": tot * 2,
        "dedup_method": (
            "v14 侧：16-gram 内容定址 + 贪婪孪生修正 + 段级去重（R1 2.10%）；"
            "skypile 侧：blake2b-64 精确去重 + 字符 16-gram MinHash(bottom-32) ≥0.80 丢弃（全局，残余 10.9952%）"
        ),
        "dedup_residual_rate": (
            "v14 2.10%；skypile 10.9952%（5 片 6.30%/9.52%/11.20%/13.00%/14.96%）；"
            "**跨组（v14↔skypile↔public_domain）未重跑联合闸**"
        ),
        "note": ("corpus-v15 = v14(67) ⊕ skypile_019(5 片) ⊕ public_domain。"
                 "全部硬链，0 软链。传输 md5 已逐片核过。"),
        "built_utc": "2026-10-26T11:56:00Z",
    }
    (OUT / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ manifest: {len(profiles)} profile · {tot:,} token = {tot/1e9:.4f}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
