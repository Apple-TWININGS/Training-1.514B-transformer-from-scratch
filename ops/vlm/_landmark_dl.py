# -*- coding: utf-8 -*-
"""中文地标弱标签图爬取（2026-11-26）：必应图搜 + 标题过滤。

规则（另一位陈深的意见）：
  · 标题必须含地标关键词才留（过滤「一张图里一半不是地标」的噪声）；
  · 每类最多 n 张，输出 JSONL：{"image","label","title","kw"}；
  · 训练时这批数据单独降 loss 权重、与通用数据 1:1 replay。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import re
import urllib.parse
import urllib.request

from PIL import Image

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
OUT = pathlib.Path("/root/autodl-tmp/vlm_scene/landmark")
KEYWORDS = ["故宫", "长城", "天安门", "鸟巢", "水立方", "东方明珠", "外滩", "西湖",
            "黄山", "泰山", "布达拉宫", "兵马俑", "敦煌莫高窟", "乐山大佛", "二校门",
            "清华园", "未名湖", "黄鹤楼", "岳阳楼", "大理三塔"]


def bing_items(kw: str, first: int = 1) -> list[tuple[str, str]]:
    q = urllib.parse.quote(kw)
    url = f"https://cn.bing.com/images/search?q={q}&form=HDRSC2&first={first}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    html = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")
    # 每条结果里的 murl 与 t（标题）配对
    items = []
    for m in re.finditer(r'murl&quot;:&quot;(https?://[^&"]+)&quot;.*?t&quot;:&quot;([^&]{0,200})', html):
        items.append((m.group(1), m.group(2)))
    if not items:
        for u in re.findall(r'murl&quot;:&quot;(https?://[^&"]+)', html):
            items.append((u, ""))
    return items


def fetch(url: str) -> Image.Image | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://cn.bing.com/"})
        raw = urllib.request.urlopen(req, timeout=20).read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if min(im.size) < 224:
            return None
        return im
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for kw in KEYWORDS:
        got = 0
        for first in (1, 36, 71):
            if got >= a.per_class:
                break
            try:
                items = bing_items(kw, first)
            except Exception as ex:
                print(f"[{kw}] 搜索失败 {str(ex)[:60]}", flush=True)
                continue
            for u, title in items:
                if got >= a.per_class:
                    break
                if title and kw not in title:      # 标题过滤
                    continue
                im = fetch(u)
                if im is None:
                    continue
                h = hashlib.md5(u.encode()).hexdigest()[:10]
                p = OUT / f"{kw}_{h}.jpg"
                if not p.exists():
                    im.save(p, "JPEG", quality=88)
                recs.append({"image": str(p), "label": kw, "title": title, "kw": kw})
                got += 1
        print(f"[{kw}] {got} 张", flush=True)
    p = OUT / "landmark_pairs.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    print(f"共 {len(recs)} 张 → {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
