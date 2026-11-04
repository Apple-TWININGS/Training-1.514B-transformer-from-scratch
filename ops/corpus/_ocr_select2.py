"""OCR 精挑细选 v2：三档
    A 档 40 本核心书   → 扫 100%
    B 档 其余         → 每 12 页取前 3 页（≈25%），只求「了解个大概」
    C 档 近重复       → 直接丢弃（98 本）

为什么这样分（用户原话）
------------------------
「那种特别重要的书也可以扫个 100%，挑个 30-40 本；其他的我猜属于边边角角，
了解一下就好了。因为这些学者也喜欢搞二创。」
—— 二创多 ⇒ 书级去重之后仍有大量衍生内容，所以 B 档只取样、不追求完整。

A 档判据（三条命中任一 + 页数门槛）
    ① 名字命中经典教材/作者表（费曼、朗道、Greiner、Susskind、Jackson、Goldstein…）
    ② 有 PDF 书签且页数 ≥ 300（正经出版物通常带目录书签）
    ③ 页数 ≥ 600（大部头，几乎都是系统教材）
同一本书只算一次，取页数最多的那版。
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
A_TARGET = 40
B_BLOCK = 12
B_HEAD = 3

#: 经典作者/教材关键词（命中即视为核心）
CANON = [
    "费曼", "feynman", "朗道", "landau", "lifshitz", "greiner", "susskind", "tong",
    "jackson", "goldstein", "sakurai", "peskin", "schroeder", "weinberg", "nolting",
    "dirac", "狄拉克", "曾谨言", "周衍柏", "郭硕鸿", "梁灿彬", "王竹溪", "赵凯华",
    "霍金", "hawking", "玻尔", "born", "pauli", "泡利", "pathria", "kittel", "ashcroft",
    "ziman", "mahan", "fetter", "coleman", "polchinski", "zubairy", "scully",
    "费米", "fermi", "aslamazov", "kittel", "范洪义",
]
#: 经管/传记/投资类——不是数理核心，A 档里要降级（用户要的是教科书，不是成功学）
DEMOTE = ["洛克菲勒", "巴菲特", "滚雪球", "投资", "经商", "传记", "领导力", "管理", "营销",
          "经济学人", "曼昆", "金融", "会计", "股票", "期货"]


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
    s = re.sub(r"(高清|扫描版|电子版|带书签|OCR|可编辑|完整版|最新版|习题解答|答案)", "", s)
    s = re.sub(r"[\s_\-—·．.]+", "", s)
    return s.lower()


def ranges_str(sel):
    if not sel:
        return ""
    out = []
    s = prev = sel[0]
    for x in sel[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append((s, prev)); s = prev = x
    out.append((s, prev))
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in out)


def block_sample(pages: int, block: int, head: int):
    sel = set()
    for a in range(1, pages + 1, block):
        sel.update(range(a, min(a + head, min(a + block - 1, pages) + 1)))
    return sorted(sel)


def main():
    rows = [r for r in csv.DictReader(open(CSV_IN, encoding="utf-8-sig", errors="replace"))
            if r.get("kind") != "text"]
    print(f"候选 {len(rows)} 本")

    info = []
    for i, r in enumerate(rows, 1):
        p = pathlib.Path(r["path"])
        if not p.exists():
            continue
        try:
            doc = fitz.open(p)
            pages = doc.page_count
            ntoc = len([t for t in doc.get_toc() if t[2] >= 1])
            h = ahash(doc[0]) if pages else 0
            doc.close()
        except Exception:  # noqa: BLE001
            continue
        info.append({"path": str(p), "title": p.stem, "norm": norm_title(p.name),
                     "pages": pages, "hash": h, "ntoc": ntoc,
                     "size": p.stat().st_size})
        if i % 300 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    print(f"可读 {len(info)} 本")

    # ── 书级去重 ────────────────────────────────────────────────
    groups = defaultdict(list)
    for it in info:
        groups["T:" + it["norm"]].append(it)
    keep, dup = [], 0
    for _, items in groups.items():
        items.sort(key=lambda x: -x["pages"])
        reps = []
        for it in items:
            if any(bin(rp["hash"] ^ it["hash"]).count("1") <= HAMM for rp in reps):
                dup += 1
            else:
                reps.append(it)
        keep.extend(reps)
    print(f"书级去重：{len(info)} → {len(keep)}（丢弃 {dup}）")

    # ── A/B 分档 ────────────────────────────────────────────────
    def core_score(it):
        s = 0
        low = it["title"].lower()
        if any(k in low for k in DEMOTE):
            return -1                      #: 直接出 A 档候选
        if any(k in low for k in CANON):
            s += 3
        if it["ntoc"] >= 5 and it["pages"] >= 300:
            s += 2
        if it["pages"] >= 600:
            s += 1
        if it["ntoc"] >= 20:
            s += 1
        return s

    for it in keep:
        it["score"] = core_score(it)
    ranked = sorted(keep, key=lambda x: (-x["score"], -x["pages"]))
    tierA = [x for x in ranked if x["score"] > 0][:A_TARGET]
    idsA = {x["path"] for x in tierA}
    tierB = [x for x in ranked if x["path"] not in idsA]

    out_rows = []
    tot = selA = selB = 0
    for it in tierA:
        sel = list(range(1, it["pages"] + 1))
        out_rows.append({"tier": "A", "path": it["path"], "title": it["title"],
                         "pages": it["pages"], "sel_pages": len(sel),
                         "coverage": 1.0, "selected": ranges_str(sel),
                         "score": it["score"], "ntoc": it["ntoc"]})
        tot += it["pages"]; selA += len(sel)
    for it in tierB:
        sel = block_sample(it["pages"], B_BLOCK, B_HEAD)
        out_rows.append({"tier": "B", "path": it["path"], "title": it["title"],
                         "pages": it["pages"], "sel_pages": len(sel),
                         "coverage": round(len(sel) / max(1, it["pages"]), 3),
                         "selected": ranges_str(sel),
                         "score": it["score"], "ntoc": it["ntoc"]})
        tot += it["pages"]; selB += len(sel)

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)

    print(f"\n=== 三档结果 ===")
    print(f"  A 档（核心，100%）: {len(tierA):3d} 本 · {selA:7,d} 页")
    print(f"  B 档（浅尝 ~25%）: {len(tierB):4d} 本 · {selB:7,d} 页")
    print(f"  C 档（近重复丢弃）: {dup:4d} 本")
    print(f"  ── 合计要 OCR {selA+selB:,} 页 / 原 {tot:,} 页 = "
          f"{(selA+selB)/max(1,tot)*100:.1f}%")
    print(f"  单机 2.5 s/页 → {(selA+selB)*2.5/3600:.1f} 小时 · "
          f"三机 → {(selA+selB)*2.5/3600/3:.1f} 小时")
    print("  A 档书目（前 12）：")
    for it in tierA[:12]:
        print(f"    {it['pages']:5d} 页 · score {it['score']} · {it['title'][:44]}")
    print(f"\n写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
