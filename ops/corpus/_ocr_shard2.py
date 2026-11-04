"""按 worklist 抽页 OCR —— 只扫清单里指定的页区间。

为什么不用「整本扫」：A 档 40 本扫 100%，B 档 998 本每 12 页取前 3 页（≈25%），
合计 32.1% 的原页数，三机 22 小时能完成；而全扫要 300 小时以上。

清单默认读 `<root>/_ocr_worklist.csv`，列里 `selected` 是 `a-b,c,d-e` 形式的页区间。
按 `--shard i --of k` 把**书**分给不同机器，互不重叠。

    python _ocr_shard2.py --root <书目录> --shard 0 --of 3
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import re
import time

import numpy as np


def parse_ranges(spec: str):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--worklist", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--dpi", type=int, default=150)
    #: 已被**视觉转写**认领的书（每行一个书名或路径片段），本脚本跳过，避免重复劳动
    ap.add_argument("--claimed", default="")
    a = ap.parse_args()

    root = pathlib.Path(a.root)
    wl = pathlib.Path(a.worklist) if a.worklist else (root / "_ocr_worklist.csv")
    outd = root / "_txt_ocr"
    outd.mkdir(parents=True, exist_ok=True)

    import pymupdf as fitz
    from rapidocr_onnxruntime import RapidOCR

    claimed = set()
    cp = pathlib.Path(a.claimed) if a.claimed else (root / "_claimed.csv")
    if cp.exists():
        for ln in cp.read_text(encoding="utf-8", errors="replace").splitlines():
            t = ln.strip().split("\t")[0].strip()
            if t and not t.startswith("#"):
                claimed.add(t.lower())
        print(f"[claimed] 跳过已被视觉转写认领的 {len(claimed)} 条", flush=True)

    rows = list(csv.DictReader(open(wl, encoding="utf-8-sig", errors="replace")))
    if claimed:
        #: 子串模糊匹配：`[离散数学] 离散数学及其应用` 要能被 `离散数学及其应用（第7版）` 命中，
        #: 反之亦然。精确匹配在标题带方括号/版本号时会漏，导致重复劳动。
        def _is_claimed(name: str) -> bool:
            n = (name or "").lower()
            if not n:
                return False
            for c in claimed:
                if c in n or n in c:
                    return True
            return False

        before = len(rows)
        rows = [r for r in rows
                if not _is_claimed(pathlib.Path(r.get("path", "")).stem)
                and not _is_claimed(r.get("title", ""))]
        print(f"[claimed] 跳过 {before - len(rows)} 本已被视觉转写认领的书", flush=True)
    mine = [r for i, r in enumerate(rows) if i % a.of == a.shard]
    tot_pages = sum(int(r["sel_pages"]) for r in mine)
    print(f"[shard {a.shard}/{a.of}] 书 {len(mine)} 本 · 待扫 {tot_pages:,} 页", flush=True)

    ocr = RapidOCR()
    done = skip = fail = 0
    pages_done = 0
    t0 = time.time()
    for i, r in enumerate(mine, 1):
        old = r.get("path") or ""
        m = re.split(r"_语料_20261027[\\/]", old, maxsplit=1)
        rel = m[1] if len(m) > 1 else pathlib.Path(old).name
        pdf = root / rel
        tier = r.get("tier", "?")
        dst = outd / f"{pdf.stem}.txt"
        if dst.exists() and dst.stat().st_size > 200:
            skip += 1
            continue
        if not pdf.exists():
            fail += 1
            print(f"  [{i}/{len(mine)}] 缺 {rel}", flush=True)
            continue
        try:
            want = parse_ranges(r["selected"])
            doc = fitz.open(pdf)
            pages = doc.page_count
            parts = []
            n = 0
            for pno in want:
                if pno < 1 or pno > pages:
                    continue
                pix = doc[pno - 1].get_pixmap(dpi=a.dpi)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n)
                res, _ = ocr(arr)
                if res:
                    parts.append("\n".join(x[1] for x in res))
                n += 1
            doc.close()
            txt = "\n\n".join(parts)
            dst.write_text(txt, encoding="utf-8")
            done += 1
            pages_done += n
            el = time.time() - t0
            print(f"  [{i}/{len(mine)}] [{tier}] {pdf.stem[:24]:24s} {n:4d}/{pages:4d} 页 "
                  f"{len(txt):6d} 字 | ok {done} skip {skip} fail {fail} | "
                  f"{pages_done/max(el,1):.2f} 页/s | {el/60:.1f} min", flush=True)
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  [{i}/{len(mine)}] ❌ {pdf.stem[:24]} {type(e).__name__}: "
                  f"{str(e)[:70]}", flush=True)
    print(f"[shard {a.shard}/{a.of}] 结束 ok={done} skip={skip} fail={fail} "
          f"pages={pages_done} {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
