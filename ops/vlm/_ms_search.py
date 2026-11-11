# -*- coding: utf-8 -*-
"""在魔塔上翻页找「中文图文对 / image-caption」数据集，打印 许可证+大小+下载量。

list_datasets 没有关键词参数，只能翻页后本地过滤（每页 100，翻 30 页 = 3000 条）。
"""
import sys
import time

from modelscope.hub.api import HubApi

KW = ("llava", "caption", "图文", "image-text", "imagetext", "coco", "flickr",
      "blip", "vqa", "multimodal", "多模态", "文图", "image_caption")
PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def main():
    api = HubApi()
    hits = []
    seen = set()
    for p in range(1, PAGES + 1):
        try:
            r = api.list_datasets(page_number=p, page_size=100)
        except Exception as e:                       # noqa: BLE001
            print(f"page {p} 失败: {type(e).__name__}: {str(e)[:80]}")
            break
        items = getattr(r, "datasets", None) or getattr(r, "items", []) or []
        if not items:
            break
        for d in items:
            rid = getattr(d, "dataset_id", "")
            if not rid or rid in seen:
                continue
            blob = (rid + " " + str(getattr(d, "description", "") or "")).lower()
            if any(k in blob for k in KW):
                seen.add(rid)
                hits.append((getattr(d, "downloads", 0) or 0, rid,
                             getattr(d, "license", "") or "?",
                             (getattr(d, "file_size", 0) or 0) / 2**30))
        time.sleep(0.05)
    hits.sort(reverse=True)
    print(f"命中 {len(hits)} 个\n")
    print(f"{'下载':>9} {'GiB':>8}  {'许可证':14s} 数据集")
    for dl, rid, lic, gb in hits[:40]:
        print(f"{dl:>9,} {gb:>8.1f}  {lic[:14]:14s} {rid}")


if __name__ == "__main__":
    main()
