# -*- coding: utf-8 -*-
"""从 ALLaVA-Caption-LAION-4V 抽子集，建场景描述训练对（2026-11-26）。

数据在 051：JSON 1.1G + images_0.zip/images_1.zip（各 ~8.7G，条目 images/<id>.jpeg）。
只抽 n 张（默认 15000）到本地目录，供 projector instruct 对齐用。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import zipfile

JSON_PATH = "/root/autodl-tmp/vlm_data/raw/allava_laion/ALLaVA-Caption-LAION-4V.json"
ZIPS = ["/root/autodl-tmp/vlm_data/raw/allava/images_0.zip",
        "/root/autodl-tmp/vlm_data/raw/allava/images_1.zip"]
OUT = pathlib.Path("/root/autodl-tmp/vlm_scene/allava")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default="/root/autodl-tmp/vlm_scene/allava_pairs.jsonl")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.seed)

    print("读 JSON …", flush=True)
    data = json.loads(pathlib.Path(JSON_PATH).read_text(encoding="utf-8"))
    print(f"共 {len(data)} 条", flush=True)

    cand = []
    for it in data:
        conv = it.get("conversations") or []
        if len(conv) < 2:
            continue
        q = (conv[0].get("value") or "").replace("<image>", "").strip()
        ans = (conv[1].get("value") or "").strip()
        img = it.get("image") or ""
        if not q or not ans or not img:
            continue
        cand.append((img, q, ans))
    rnd.shuffle(cand)
    cand = cand[: a.n]
    print(f"候选 {len(cand)} 条，开始抽图", flush=True)

    pairs = []
    zips = [zipfile.ZipFile(z) for z in ZIPS]
    names = {z.filename: set(z.namelist()) for z in zips}
    got = 0
    for img, q, ans in cand:
        entry = img.split("allava_laion/", 1)[-1] if "allava_laion/" in img else img
        if not entry.startswith("images/"):
            entry = "images/" + pathlib.Path(entry).name
        target = None
        for z in zips:
            if entry in names[z.filename]:
                target = z
                break
        if target is None:
            continue
        dst = OUT / pathlib.Path(entry).name
        if not dst.exists():
            try:
                dst.write_bytes(target.read(entry))
            except Exception:
                continue
        pairs.append({"image": str(dst), "prompt": q, "answer": ans})
        got += 1
        if got % 2000 == 0:
            print(f"  抽图 {got}/{len(cand)}", flush=True)
    for z in zips:
        z.close()
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pairs), encoding="utf-8")
    print(f"完成 {len(pairs)} 条 → {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
