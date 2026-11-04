"""在 worker 上清理 books 目录：只留「还需要 OCR」的书。

判据（三条全满足才留）
----------------------
① 该书标题在 `_ocr_worklist.csv` 里（说明它确实缺文字层、需要 OCR）
② 该书没有被视觉转写认领（`_claimed.csv`）
③ 该书还没有产出 txt（`_txt_ocr/<stem>.txt` 不存在或太小）

要删的三类
----------
· 有文字层的书（本来就不在 worklist 里）—— 它们该走文本抽取，不该 OCR
· 已被视觉转写做过的书
· 已经 OCR 完的书（txt 已产出）

默认 dry-run，加 `--apply` 才真删。
"""
from __future__ import annotations

import argparse
import csv
import pathlib

BOOKS = pathlib.Path(r"D:\from-laptop\books")
OUTDIR = BOOKS / "_txt_ocr"


def norm(s: str) -> str:
    import re
    s = s.lower()
    s = re.sub(r"[\[\]【】()（）]", "", s)
    s = re.sub(r"第\s*\d+\s*版", "", s)
    s = re.sub(r"[\s_\-—·．.]+", "", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--worklist", default=str(BOOKS / "_ocr_worklist.csv"))
    ap.add_argument("--claimed", default=str(BOOKS / "_claimed.csv"))
    a = ap.parse_args()

    wl = list(csv.DictReader(open(a.worklist, encoding="utf-8-sig", errors="replace")))
    want = {norm(pathlib.Path(r["path"]).stem): pathlib.Path(r["path"]).stem for r in wl}
    want |= {norm(r.get("title", "")): r.get("title", "") for r in wl}
    print(f"OCR 队列 {len(wl)} 本 · 归一化键 {len(want)} 个")

    claimed = set()
    cp = pathlib.Path(a.claimed)
    if cp.is_file():
        for ln in cp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                claimed.add(norm(ln))
    print(f"已认领 {len(claimed)} 本")

    pdfs = sorted(BOOKS.rglob("*.pdf"))
    print(f"目录里 PDF {len(pdfs)} 个\n")

    keep, drop = [], []
    for p in pdfs:
        stem = p.stem
        n = norm(stem)
        done = (OUTDIR / f"{stem}.txt")
        is_done = done.is_file() and done.stat().st_size > 200
        in_wl = n in want or any(k and (k in n or n in k) for k in want)
        is_claimed = any(c and (c in n or n in c) for c in claimed)
        size = p.stat().st_size
        if in_wl and not is_claimed and not is_done:
            keep.append((p, size))
        else:
            reason = ("已 OCR" if is_done else
                      "已被视觉转写" if is_claimed else
                      "不在 OCR 队列（有文字层或非本书目）")
            drop.append((p, size, reason))

    ks = sum(s for _p, s in keep)
    ds = sum(s for _p, s, _r in drop)
    print(f"留下 {len(keep)} 本 · {ks/1e9:.2f} GB（仍需 OCR）")
    print(f"删除 {len(drop)} 本 · {ds/1e9:.2f} GB")
    from collections import Counter
    for r, n in Counter(x[2] for x in drop).most_common():
        print(f"   {r}: {n} 本")

    print("\n删除样例（前 8）：")
    for p, s, r in drop[:8]:
        print(f"   [{r}] {p.name[:60]}  ({s/1e6:.1f} MB)")

    if not a.apply:
        print("\n（dry-run，未删除。加 --apply 执行）")
        return 0

    ok = 0
    for p, _s, _r in drop:
        try:
            p.unlink()
            ok += 1
        except OSError as e:
            print(f"   ❌ {p.name}: {e}")
    print(f"\n已删除 {ok}/{len(drop)} 个文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
