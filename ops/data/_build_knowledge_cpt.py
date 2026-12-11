#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""建「知识 CPT」语料池：/root/autodl-tmp/corpus-knowledge-cpt

设计（2026-12-11，task-3）
------------------------
目标配比（按 sample_weight）：维基 50% · 百科/图书 20% · 代码 15% · 中文通用+回放 15%。
两种规模：

1) 池子 `corpus-knowledge-cpt/`：权重合计 **2.0B**（给 1.5B 全量预算设计；
   1.5B 预算 = 每桶 0.75 遍）。
2) pilot A `corpus-knowledge-cpt/pilotA/`：权重合计 **300M** = 全量预算的 1/5，
   同样的 50/20/15/15；unique 649M，各桶遍数（wiki 0.78 / 百科 0.60 / 代码 0.15 /
   中文回放 0.79）与全量池（0.745 / 0.664 / 0.15 / 0.64）基本对齐。
3) pilot B `corpus-knowledge-cpt/pilotB/`：与 A 完全相同，**只把 wiki 从 4 片减到 1 片**
   （47.9M unique → wiki 3.13 遍），用来回答"机理上行不行"（重复够就能学会）；
   探针事实全部落在 shard 0001，A 看 ~0.78 遍、B 看 ~3 遍，可直接对比。

数据来源（软链接，不复制）
--------------------------
`/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d`：
  · new_encyclopedia/zhwiki_clean__zhwiki_p0_00XX.bin  ← 中文维基（1.725B，36 shard）
  · new_encyclopedia/books_zh2__*.bin                  ← 扫描图书（252M）
  · new_encyclopedia/encyclopedia__enc0x_*.bin         ← 百科条目（739M，19 shard）
  · replay_code/…                                      ← 代码回放（1.2B，1 shard）
  · new_foreign_code/…                                 ← 英文代码（782M，8 shard）
  · new_zh/… / replay_zh/…                             ← 中文网页 / 中文回放

为什么从 code18d 取：这是**未做 200M 头部截断**的 full pool，1.79B 维基在这里
（被截断的 corpus-v2-full-v8ianneal-clean 里维基是 0）。

用法
----
    python ops/data/_build_knowledge_cpt.py            # 建池子 + pilot 切片
    python ops/data/_build_knowledge_cpt.py --verify   # 只校验已有产物
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

SRC = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d")
DST = pathlib.Path("/root/autodl-tmp/corpus-knowledge-cpt")
TOKENIZER = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

#: 池子：profile -> (源目录, shard 文件列表, sample_weight=目标 token)
#: 权重合计 2.0B = 1.00 + 0.40 + 0.30 + 0.30
POOL = {
    "wiki": dict(
        src="new_encyclopedia",
        files=[f"zhwiki_clean__zhwiki_p0_{i:04d}.bin" for i in range(1, 22)],  # 21/36 shard
        weight=1_000_000_000,
        note="中文维基 1.79B 池里的 21 个 shard（≈1.006B）",
    ),
    "encyclopedia": dict(
        src="new_encyclopedia",
        files=["books_zh2__train.bin", "books_zh2__val.bin",
               "encyclopedia__enc00_000.bin", "encyclopedia__enc00_001.bin",
               "encyclopedia__enc00_002.bin", "encyclopedia__enc00_003.bin"],
        weight=400_000_000,
        note="扫描图书 252M + 百科条目 enc00_000..003",
    ),
    "code": dict(
        src=None,  # 两个源目录
        files=[],
        weight=300_000_000,
        note="replay_code 1.2B + new_foreign_code 前 3 shard",
    ),
    "zh_replay": dict(
        src=None,
        files=[],
        weight=300_000_000,
        note="new_zh 2 shard + replay_zh 2 shard",
    ),
}

#: 上面 code / zh_replay 的多源清单：(src_dir, file) 列表
POOL_MULTI = {
    "code": [("replay_code", "v8i4_replay_code_clean__part-000.bin"),
             ("new_foreign_code", "v8h_new_foreign_code_f__new_foreign_code_f-000.bin"),
             ("new_foreign_code", "v8h_new_foreign_code_f__new_foreign_code_f-001.bin"),
             ("new_foreign_code", "v8h_new_foreign_code_f__new_foreign_code_f-002.bin")],
    "zh_replay": [("new_zh", "v8i2_zh_clean__new_zh_ladder-000.bin"),
                  ("new_zh", "v8i2_zh_clean__new_zh_ladder-001.bin"),
                  ("replay_zh", "v8h_replay_zh_clean__replay_zh_clean-000.bin"),
                  ("replay_zh", "v8h_replay_zh_clean__replay_zh_clean-001.bin")],
}

#: pilot A（主实验，1/5 预算）与 pilot B（重复诊断臂）。
#: 两臂权重都是 150/60/45/45 M，唯一差别是 wiki 取几片：
#:   A: wiki 0001..0004（191.8M unique → 0.78 遍，与全量池 0.745 遍对齐）
#:   B: wiki 0001      （ 47.9M unique → 3.13 遍，测"机理上限"）
#: 探针事实全部取自 wiki shard 0001 —— A 看 ~0.78 遍，B 看 ~3 遍，可直接对比。
PILOT_A = {
    "wiki": dict(
        src="new_encyclopedia",
        files=[f"zhwiki_clean__zhwiki_p0_{i:04d}.bin" for i in range(1, 5)],  # 4/36
        weight=150_000_000,
        note="中文维基 shard 0001..0004（191.8M unique，0.78 遍 ≈ 全量池 0.745）",
    ),
    "encyclopedia": dict(
        src="new_encyclopedia",
        files=["encyclopedia__enc00_000.bin", "encyclopedia__enc00_001.bin"],
        weight=60_000_000,
        note="百科条目 2 shard（100M unique，0.60 遍；books 单 shard 250M 放不进切片，全量池里有）",
    ),
    "code": dict(
        files=[("new_foreign_code", f"v8h_new_foreign_code_f__new_foreign_code_f-{i:03d}.bin")
               for i in range(3)],
        weight=45_000_000,
        note="英文代码 3 shard（300M unique，0.15 遍 = 全量池的代码遍数）",
    ),
    "zh_replay": dict(
        files=[("replay_zh", "v8h_replay_zh_clean__replay_zh_clean-001.bin")],
        weight=45_000_000,
        note="中文回放 1 shard（57M unique，0.79 遍）",
    ),
}

#: B = A 的复制，只把 wiki 换成单片
PILOT_B = {k: dict(v) for k, v in PILOT_A.items()}
PILOT_B["wiki"] = dict(
    src="new_encyclopedia",
    files=["zhwiki_clean__zhwiki_p0_0001.bin"],
    weight=150_000_000,
    note="中文维基仅 shard 0001（47.9M unique，3.13 遍）—— 探针事实全部在这一片",
)


def tokens_of(manifest: dict, src_dir: str, fname: str) -> int:
    prof = manifest["profiles"][src_dir]
    for s in prof["shards"]:
        if s["file"] == fname:
            return int(s["tokens"])
    raise KeyError(f"{src_dir}/{fname} 不在 code18d manifest 里")


def build_manifest(manifest: dict, spec: dict, version: str, note: str) -> dict:
    profiles, total_w, total_t = {}, 0, 0
    for name, info in spec.items():
        pairs = info.get("files") or []
        # 统一成 (src_dir, fname)
        norm = []
        for item in pairs:
            if isinstance(item, tuple):
                norm.append(item)
            else:
                norm.append((info["src"], item))
        shards = []
        for src_dir, fname in norm:
            shards.append({"file": f"{src_dir}/{fname}",
                           "src": src_dir,
                           "tokens": tokens_of(manifest, src_dir, fname)})
        t = sum(s["tokens"] for s in shards)
        profiles[name] = {"shards": shards, "train_tokens": t,
                          "sample_weight": info["weight"], "note": info["note"]}
        total_w += info["weight"]
        total_t += t
    return {
        "eos": 1, "vocab_size": 65536, "tokenizer": TOKENIZER,
        "corpus_version": version,
        "profiles": profiles,
        "total_train_tokens": total_t,
        "total_sample_weight": total_w,
        "notes": note,
    }


def link_all(root: pathlib.Path, manifest: dict) -> None:
    for name, prof in manifest["profiles"].items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for s in prof["shards"]:
            target = SRC / s["file"]
            link = d / pathlib.Path(s["file"]).name
            if link.is_symlink() or link.exists():
                if link.is_symlink() and os.readlink(link) == str(target):
                    continue
                link.unlink()
            link.symlink_to(target)
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def verify(root: pathlib.Path, manifest: dict) -> list[str]:
    errs = []
    for name, prof in manifest["profiles"].items():
        d = root / name
        if not d.is_dir():
            errs.append(f"缺目录 {d}")
            continue
        files = sorted(d.glob("*.bin"))
        want = sorted(pathlib.Path(s["file"]).name for s in prof["shards"])
        got = sorted(f.name for f in files)
        if want != got:
            errs.append(f"{name} 文件不一致 want={want} got={got}")
        for f in files:
            if not f.is_symlink():
                errs.append(f"{f} 不是软链接")
            elif not f.resolve().is_file():
                errs.append(f"{f} 软链接断了")
            else:
                sz = f.stat().st_size // 2
                tok = next(s["tokens"] for s in prof["shards"]
                           if pathlib.Path(s["file"]).name == f.name)
                if sz != tok:
                    errs.append(f"{f} 大小/声明 token 不一致 {sz} != {tok}")
    tot_w = sum(p["sample_weight"] for p in manifest["profiles"].values())
    if abs(tot_w - manifest["total_sample_weight"]) > 1:
        errs.append(f"权重合计 {tot_w} != {manifest['total_sample_weight']}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        for root, man in ((DST, "manifest.json"),
                          (DST / "pilotA", "manifest.json"),
                          (DST / "pilotB", "manifest.json")):
            m = json.loads((root / man).read_text(encoding="utf-8"))
            errs = verify(root, m)
            print(f"[{'OK' if not errs else 'FAIL'}] {root} · profiles={len(m['profiles'])}"
                  f" · weight={m['total_sample_weight']/1e9:.3f}B"
                  f" · train_tokens={m['total_train_tokens']/1e9:.3f}B")
            for e in errs:
                print("   -", e)
        return 0

    src_man = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    for _name, _items in POOL_MULTI.items():
        POOL[_name]["files"] = list(_items)

    pool = build_manifest(
        src_man, POOL, "knowledge-cpt-pool-20261211",
        "知识 CPT 2B 池（task-3）：wiki 50% / 百科图书 20% / 代码 15% / 中文+回放 15%；"
        "全部软链接到 corpus-v2-full-v8ianneal-code18d，不复制 bin。")
    DST.mkdir(parents=True, exist_ok=True)
    link_all(DST, pool)
    print(f"池子 manifest: {DST/'manifest.json'} · weight={pool['total_sample_weight']/1e9:.2f}B")

    pilots = []
    for _name, _spec, _desc in (
            ("pilotA", PILOT_A, "1/5 预算；wiki 4 片 = 0.78 遍，与全量池 0.745 遍对齐"),
            ("pilotB", PILOT_B, "重复诊断臂；wiki 仅 1 片 = 3.13 遍")):
        _m = build_manifest(
            src_man, _spec, f"knowledge-cpt-{_name}-20261211",
            f"知识 CPT {_name}（300M 预算，配比 50/20/15/15；{_desc}）。"
            "探针事实全部取自 wiki shard 0001。")
        _pdir = DST / _name
        _pdir.mkdir(parents=True, exist_ok=True)
        link_all(_pdir, _m)
        print(f"{_name} manifest: {_pdir/'manifest.json'} "
              f"· weight={_m['total_sample_weight']/1e9:.3f}B")
        pilots.append((_pdir, _m))

    for root, m in [(DST, pool)] + pilots:
        errs = verify(root, m)
        print(f"[{'OK' if not errs else 'FAIL'}] {root} · profiles={len(m['profiles'])}"
              f" · unique={m['total_train_tokens']/1e9:.3f}B")
        for e in errs:
            print("   -", e)
        # 配比表
        tw = m["total_sample_weight"]
        for name, prof in m["profiles"].items():
            print(f"    {name:14s} weight {prof['sample_weight']/1e6:8.1f}M "
                  f"({prof['sample_weight']/tw*100:5.1f}%) · unique {prof['train_tokens']/1e6:8.1f}M "
                  f"· 遍数@{m['total_sample_weight']/1e9:.2f}B = "
                  f"{prof['sample_weight']/prof['train_tokens']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
