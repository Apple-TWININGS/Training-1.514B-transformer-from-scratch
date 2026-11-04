# -*- coding: utf-8 -*-
"""只补正 corpus-v15/manifest.json 的**元数据**（不动 bin、不动 profile 账目）。

为什么补：
  - 另一路 Agent 19:59 重建了 v15，manifest 里**缺 `corpus_version`**（下游按版本号筛会漏）
  - `skypile_019` 残余率写成 3.10%，源 manifest 实际是 **10.9952%**
    （5 片 6.2951 / 9.5197 / 11.1999 / 13.0016 / 14.9596%）
  - 新 profile 缺 origin

原子替换：tmp → fsync → os.replace。
"""
import json
import os
import pathlib

P = pathlib.Path("/root/autodl-tmp/corpus-v15/manifest.json")
m = json.loads(P.read_text(encoding="utf-8"))

before = dict(
    corpus_version=m.get("corpus_version"),
    residual=m.get("dedup_residual_rate"),
    total=m.get("total_train_tokens"),
)

m["corpus_version"] = "v15"
m["derived_from"] = "corpus-v14"
m["dedup_residual_rate"] = (
    "v14 侧 2.10%；skypile_019 侧 10.9952%（5 片 6.2951/9.5197/11.1999/13.0016/14.9596%）；"
    "public_domain 与 novel 0.06%；**跨组（v14↔skypile↔public_domain）未重跑联合闸**"
)
if "skypile_019" in m["profiles"]:
    m["profiles"]["skypile_019"]["origin"] = "skypile-150b / 019 生产（2026-10-26）"
    m["profiles"]["skypile_019"]["docs"] = 9_848_095
if "public_domain" in m["profiles"]:
    m["profiles"]["public_domain"]["origin"] = "public-domain / 25 本公版小说 2,381 篇"
m["note"] = (m.get("note", "") + " | 元数据补正 2026-10-26T12:20Z：补 corpus_version、"
             "修正 skypile 残余率 3.10%→10.9952%。")

tmp = P.with_suffix(".json.tmp")
tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
with open(tmp, "rb") as f:
    os.fsync(f.fileno())
os.replace(tmp, P)

print("before:", before)
print("after :", m["corpus_version"], m["dedup_residual_rate"][:40], m["total_train_tokens"])
