"""OCR 前的精挑细选：① 书级近似去重 ② 按章节取头尾页。

为什么要做（用户原话）
----------------------
「如果有差不多内容的就丢弃，因为到时候扫出来还要再去重；然后在挑出来的里面
扫 50–70% 的内容，每章扫个头几个和尾几页。」

① 书级去重
    没有文字层（正是要 OCR 的那批），所以不能用文本相似度。改用**首页缩略图的
    平均哈希**（64 bit）+ 归一化标题 + 页数量级：
      · 哈希汉明距离 ≤ 10 → 视为同一本书的不同扫描/版本，只留页数最多的那本
      · 归一化标题相同（去掉「第X版/上下册/全X册/高清」等）也归一组
② 章节抽样
    优先用 PDF 自带书签（`doc.get_toc()`）：每一章取「前 3 页 + 后 2 页」（短章全取）；
    没有书签就按 4 页一个块，每块取前 2 + 后 1。
    目标覆盖率 50–70%，具体每本算出来写进清单，可核对。

产出：E:\\BaiduNetdiskDownload\\_ocr_worklist.csv
    列 path,title,pages,selected(string),sel_pages,coverage
"""
from __future__ import annotations

import csv
import pathlib
import re
from collections import defaultdict

import numpy as np
import pymupdf as fitz

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
CSV_IN = BASE / "_pdf_split.csv"
OUT = BASE / "_ocr_worklist.csv"
HAMM = 10


def ahash(page, size=8) -> int:
    pix = page.get_pixmap(dpi=36, colorspace=fitz.csGRAY)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    h, w = arr.shape
    sh, sw = max(1, h // size), max(1, w // size)
    small = arr[: sh * size, : sw * size].reshape(size, sh, size, sw).mean(axis=(1, 3))
    bits = (small > small.mean()).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def norm_title(s: str) -> str:
    s = re.sub(r"\.pdf$", "", s, flags=re.I)
    s = re.sub(r"[（(\[].*?[)）\]]", "", s)
    s = re.sub(r"第\s*[0-9一二三四五六七八九十]+\s*版", "", s)
    s = re.sub(r"(上|中|下)\s*册", "", s)
    s = re.sub(r"全\s*[0-9一二三四五六七八九十]+\s*册", "", s)
    s = re.sub(r"(高清|扫描版|电子版|带书签|OCR|可编辑|完整版|最新版)", "", s)
    s = re.sub(r"[\s_\-—·．.]+", "", s)
    return s.lower()


def chapter_ranges(doc, pages: int):
    """返回要 OCR 的页号列表（1-based）。优先书签，否则按块取头尾。"""
    sel = set()
    toc = []
    try:
        toc = [t for t in doc.get_toc() if t[2] >= 1]
    except Exception:  # noqa: BLE001
        toc = []
    #: 只取层级 1 的章（层级太细会切太碎）
    ch = sorted({t[2] for t in toc if t[0] == 1}) if toc else []
    if len(ch) >= 3:
        bounds = ch + [pages + 1]
        for i in range(len(bounds) - 1):
            a, b = bounds[i], min(bounds[i + 1] - 1, pages)
            if b < a:
                continue
            n = b - a + 1
            if n <= 8:
                sel.update(range(a, b + 1))
            else:
                sel.update(range(a, a + 3))          #: 章头 3 页
                sel.update(range(b - 1, b + 1))      #: 章尾 2 页
        return sorted(sel), "toc"
    #: 无书签：4 页一块，每块取前 2 + 后 1
    for a in range(1, pages + 1, 4):
        b = min(a + 3, pages)
        sel.update(range(a, min(a + 2, b + 1)))
        sel.add(b)
    return sorted(sel), "block"


def main():
    rows = [r for r in csv.DictReader(open(CSV_IN, encoding="utf-8-sig", errors="replace"))
            if r.get("kind") != "text"]
    print(f"候选 {len(rows)} 本 · 先算首页哈希做书级去重")

    info = []
    for i, r in enumerate(rows, 1):
        p = pathlib.Path(r["path"])
        if not p.exists():
            continue
        try:
            doc = fitz.open(p)
            pages = doc.page_count
            h = ahash(doc[0]) if pages else 0
            doc.close()
        except Exception:  # noqa: BLE001
            continue
        info.append({"path": str(p), "title": p.stem, "norm": norm_title(p.name),
                     "pages": pages, "hash": h, "size": p.stat().st_size})
        if i % 200 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    print(f"可读 {len(info)} 本")

    # ── ① 书级去重：标题归组 + 哈希归组 ────────────────────────
    groups = defaultdict(list)
    for it in info:
        groups["T:" + it["norm"]].append(it)
    #: 哈希再并一档：只在同标题组里比，跨标题用哈希容易误并（很多书首页都是目录页）
    dup_drop = 0
    keep = []
    for key, items in groups.items():
        items.sort(key=lambda x: -x["pages"])
        reps = []
        for it in items:
            same = None
            for rp in reps:
                if bin(rp["hash"] ^ it["hash"]).count("1") <= HAMM:
                    same = rp
                    break
            if same:
                dup_drop += 1
            else:
                reps.append(it)
        keep.extend(reps)
    print(f"书级去重：{len(info)} → {len(keep)} 本（丢弃 {dup_drop} 本近重复）")

    # ── ② 章节抽样 ──────────────────────────────────────────────
    out_rows = []
    tot_pages = sel_pages = 0
    for it in keep:
        try:
            doc = fitz.open(it["path"])
            sel, how = chapter_ranges(doc, it["pages"])
            doc.close()
        except Exception:  # noqa: BLE001
            continue
        sel = [x for x in sel if 1 <= x <= it["pages"]]
        if not sel:
            continue
        #: 转成「区间串」便于执行：1-3,20-21,...
        rngs = []
        s = prev = sel[0]
        for x in sel[1:]:
            if x == prev + 1:
                prev = x
                continue
            rngs.append((s, prev)); s = prev = x
        rngs.append((s, prev))
        spec = ",".join(f"{a}-{b}" if a != b else str(a) for a, b in rngs)
        cov = len(sel) / max(1, it["pages"])
        out_rows.append({"path": it["path"], "title": it["title"], "pages": it["pages"],
                         "selected": spec, "sel_pages": len(sel),
                         "coverage": round(cov, 3), "how": how})
        tot_pages += it["pages"]
        sel_pages += len(sel)

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)

    print(f"\n=== 抽样结果 ===")
    print(f"  书数        : {len(out_rows)}")
    print(f"  原总页数    : {tot_pages:,}")
    print(f"  实际要 OCR  : {sel_pages:,} 页")
    print(f"  覆盖率      : {sel_pages/max(1,tot_pages)*100:.1f}%")
    print(f"  按 2.5 s/页 : {sel_pages*2.5/3600:.1f} 小时（单机）")
    print(f"  三机分片    : {sel_pages*2.5/3600/3:.1f} 小时")
    toc_n = sum(1 for r in out_rows if r["how"] == "toc")
    print(f"  用书签切章  : {toc_n} 本 · 按块切: {len(out_rows)-toc_n} 本")
    print(f"\n写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
