# -*- coding: utf-8 -*-
"""把 ALLaVA-LAION 按 caption 关键词路由到 自然/建筑/人物/物体（2026-11-12）

为什么不用 Places365：HF 上几个 id 都 404 了。而 ALLaVA 的 LAION 图已经在本地，
caption 是英文长描述，**按关键词就能切出自然/建筑/人物**，零额外下载。

两个阶段：
  --route    只读 caption json，按关键词打标签，写 labels.jsonl（很快）
  --extract  按标签从 zip 里取图，缩放到 384，写 <out>/<cat>/pairs.jsonl（慢，CPU）

zip 结构：images_0.zip 里是 ``images/<id>.jpeg``；
caption json 里 ``image`` 字段是 ``allava_laion/images/<id>.jpeg``，id 能对上。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import zipfile

#: 关键词表（小写匹配；按顺序优先，命中即停）
RULES = [
    ("nature", [
        "mountain", "volcano", "beach", "coast", "ocean", "sea ", "lake", "river",
        "waterfall", "forest", "woods", "tree", "grass", "field", "meadow", "garden",
        "park", "sky", "cloud", "sunset", "sunrise", "desert", "canyon", "snow",
        "glacier", "island", "valley", "cliff", "flower", "landscape", "nature",
        "hill", "pond", "stream", "rainbow", "storm", "fog", "winter", "autumn",
    ]),
    ("building", [
        "building", "architecture", "skyscraper", "tower", "bridge", "church",
        "cathedral", "temple", "castle", "palace", "facade", "apartment", "house",
        "warehouse", "factory", "office", "museum", "library", "airport", "station",
        "street", "city", "downtown", "courtyard", "wall", "roof", "window",
        "interior", "room", "kitchen", "classroom", "restaurant", "shop", "store",
    ]),
    ("people", [
        "man", "woman", "people", "person", "child", "boy", "girl", "crowd",
        "portrait", "face", "worker", "family", "group of", "man's", "woman's",
    ]),
    ("object", [
        "phone", "laptop", "computer", "bottle", "cup", "chair", "table", "food",
        "car", "bike", "bicycle", "book", "sign", "logo", "package", "tool",
        "machine", "device", "camera", "watch", "shoe", "clothes", "furniture",
    ]),
]

CJK = re.compile(r"[\u4e00-\u9fff]")


def classify(cap: str) -> str:
    low = " " + cap.lower() + " "
    for cat, kws in RULES:
        if any(k in low for k in kws):
            return cat
    return "other"


def caption_of(rec) -> str:
    for c in rec.get("conversations") or []:
        if c.get("from") == "gpt":
            return str(c.get("value", ""))
    return ""


def zip_index(zip_path):
    """id → zip 内路径。"""
    idx = {}
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            base = os.path.basename(n)
            if base:
                idx[os.path.splitext(base)[0]] = n
    return idx


def do_route(args):
    print(f"读 caption {args.captions} …", flush=True)
    data = json.load(open(args.captions, encoding="utf-8"))
    print(f"  记录 {len(data):,}", flush=True)
    ids = {}
    for z in args.zips:
        ids.update(zip_index(z))
        print(f"  {os.path.basename(z)}: {len(ids):,} 张图索引", flush=True)

    out, cnt = [], {}
    for rec in data:
        img = str(rec.get("image", ""))
        sid = os.path.splitext(os.path.basename(img))[0]
        if sid not in ids:
            continue
        cap = caption_of(rec).strip()
        if not cap:
            continue
        cat = classify(cap)
        cnt[cat] = cnt.get(cat, 0) + 1
        out.append({"id": sid, "cat": cat, "caption": cap})
    p = os.path.join(args.out, "labels.jsonl")
    os.makedirs(args.out, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = sum(cnt.values()) or 1
    print(f"\n写出 {len(out):,} 条 → {p}")
    for c, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print(f"  {c:<10}{n:>8,}  {100*n/tot:5.1f}%")
    return 0


def do_extract(args):
    from PIL import Image
    labels = [json.loads(l) for l in open(os.path.join(args.out, "labels.jsonl"), encoding="utf-8")]
    want = set(args.cats.split(","))
    labels = [r for r in labels if r["cat"] in want]
    print(f"待抽取 {len(labels):,} 张（类别 {sorted(want)}）", flush=True)

    per = {c: open(os.path.join(args.out, c, "pairs.jsonl"), "a", encoding="utf-8")
           for c in want if os.makedirs(os.path.join(args.out, c), exist_ok=True) is None}
    idx = {}
    for z in args.zips:
        idx.update(zip_index(z))
    by_zip = {}
    for r in labels:
        by_zip.setdefault(os.path.basename(idx[r["id"]]), []).append(r)

    done = 0
    for z in args.zips:
        #: 每个 zip 单独扫一遍，按 id 建表，避免反复打开
        with zipfile.ZipFile(z) as zf:
            names = set(zf.namelist())
            for r in labels:
                n = idx.get(r["id"])
                if not n or n not in names:
                    continue
                try:
                    with zf.open(n) as fh:
                        im = Image.open(fh).convert("RGB")
                        im.thumbnail((args.size, args.size))
                        dst = os.path.join(args.out, r["cat"], r["id"] + ".jpg")
                        im.save(dst, quality=90)
                except Exception:
                    continue
                f = per.get(r["cat"])
                if f:
                    f.write(json.dumps({"image": dst, "text": r["caption"],
                                        "src": "allava_laion"}, ensure_ascii=False) + "\n")
                done += 1
                if done % 5000 == 0:
                    print(f"  已抽 {done:,}", flush=True)
    for f in per.values():
        f.close()
    print(f"完成，抽出 {done:,} 张")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", default="/root/autodl-tmp/vlm_data/raw/allava_laion/ALLaVA-Caption-LAION-4V.json")
    ap.add_argument("--zips", nargs="+", default=[
        "/root/autodl-tmp/vlm_data/raw/allava/images_0.zip",
        "/root/autodl-tmp/vlm_data/raw/allava/images_1.zip"])
    ap.add_argument("--out", default="/root/autodl-tmp/vlm_data/mix")
    ap.add_argument("--mode", choices=["route", "extract"], required=True)
    ap.add_argument("--cats", default="nature,building,people,object")
    ap.add_argument("--size", type=int, default=384)
    a = ap.parse_args()
    return do_route(a) if a.mode == "route" else do_extract(a)


if __name__ == "__main__":
    raise SystemExit(main())
