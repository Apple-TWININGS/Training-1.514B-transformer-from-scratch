# -*- coding: utf-8 -*-
"""扫 corpus-65k 下所有 profile 目录，按分片字节数补写/更新 manifest（幂等）。

为什么单独写：并行切分多路时，若每路都去写同一个 manifest.json 会互相覆盖
（最终只留下最后一路）。所以切分时统一 `--no-manifest`，跑完由这里一次性对齐：
    train_tokens = Σ(分片字节数 // 2)
    val_tokens   = val.bin 字节数 // 2
"""
from __future__ import annotations

import json
import os
import pathlib

CORPUS = pathlib.Path("/root/autodl-tmp/corpus-65k")


def main() -> int:
    man_p = CORPUS / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    profs = man.setdefault("profiles", {})
    changed = 0
    for d in sorted(CORPUS.iterdir()):
        if not d.is_dir():
            continue
        shards = sorted(d.glob("train-*.bin"))
        if not shards:
            continue
        items = [{"file": s.name, "tokens": s.stat().st_size // 2} for s in shards]
        total = sum(i["tokens"] for i in items)
        val = d / "val.bin"
        rec = {"train_tokens": total, "shards": items,
               "val_tokens": (val.stat().st_size // 2) if val.is_file() else 0}
        if profs.get(d.name) != rec:
            profs[d.name] = rec
            changed += 1
            print(f"  ✓ {d.name}: {total/1e9:.3f}B token · {len(items)} 片")
    tmp = man_p.with_suffix(".json.part")
    tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, man_p)
    tot = sum(v["train_tokens"] for v in profs.values())
    print(f"manifest 更新 {changed} 个 profile · 全量 {tot/1e9:.3f}B token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
