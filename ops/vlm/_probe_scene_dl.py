# -*- coding: utf-8 -*-
"""视觉冒烟：从必应图片搜索抓 11 类目标图（2026-11-26）。

说明：服务器无法直连 Wikimedia/GitHub，必应图片搜索可用；只做小样本探测，
每个关键词抓 1–2 张、失败自动换下一张。
"""
from __future__ import annotations

import io
import pathlib
import re
import sys
import urllib.parse
import urllib.request

from PIL import Image

OUT = pathlib.Path("/root/autodl-tmp/vlm_probe")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
KEYWORDS = ["故宫", "长城", "落日", "大海", "鲸鱼", "二校门",
            "樱花", "小汽车", "迪士尼城堡", "手机", "办公楼"]


def bing_urls(kw: str, n: int = 6) -> list[str]:
    q = urllib.parse.quote(kw)
    url = f"https://cn.bing.com/images/search?q={q}&form=HDRSC2&first=1"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
    urls = re.findall(r'murl&quot;:&quot;(https?://[^&"]+)', html)
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u); out.append(u)
        if len(out) >= n:
            break
    return out


def fetch(url: str) -> Image.Image | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://cn.bing.com/"})
        raw = urllib.request.urlopen(req, timeout=20).read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if min(im.size) < 200:
            return None
        return im
    except Exception:
        return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    got = 0
    for i, kw in enumerate(KEYWORDS):
        urls = []
        try:
            urls = bing_urls(kw)
        except Exception as ex:
            print(f"[{kw}] 搜索失败 {str(ex)[:60]}", flush=True)
        ok = False
        for u in urls:
            im = fetch(u)
            if im is None:
                continue
            p = OUT / f"{i:02d}_{kw}.jpg"
            im.save(p, "JPEG", quality=90)
            print(f"[{kw}] {im.size} -> {p.name} ({u[:70]})", flush=True)
            got += 1
            ok = True
            break
        if not ok:
            print(f"[{kw}] 没抓到可用图", flush=True)
    print(f"共 {got}/{len(KEYWORDS)} 张")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
