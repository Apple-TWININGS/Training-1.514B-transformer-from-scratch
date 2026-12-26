#!/bin/bash
#: 019 端：按清单从本机 8100 拉 PDF（跳过已存在的），然后并行 OCR。
#: 用法: bash _019_ocr_run.sh [download|ocr|all]
set -u
BASE=${HOME}/ocr_pdf
LIST=${HOME}/_ocr_019_list.tsv
OUT=${HOME}/ocr_txt
LOG=${HOME}/_ocr_019.log
mkdir -p "$BASE" "$OUT"
: >> "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

dl() {
  say "开始下载（清单 $(wc -l < "$LIST") 本）"
  local n=0 ok=0
  while IFS=$'\t' read -r rel url selp pages; do
    n=$((n+1))
    local dst="$BASE/$rel"
    if [ -s "$dst" ]; then continue; fi
    mkdir -p "$(dirname "$dst")"
    if curl -sS --max-time 300 -o "$dst.part" "$url" && [ -s "$dst.part" ]; then
      mv "$dst.part" "$dst"; ok=$((ok+1))
    else
      rm -f "$dst.part"; say "  ❌ $rel"
    fi
    if [ $((n % 25)) -eq 0 ]; then
      say "  下载 $n/$(( $(wc -l < "$LIST") )) · 成功 $ok · 已占 $(du -sh "$BASE" | cut -f1)"
    fi
  done < "$LIST"
  say "下载结束 · 新下 $ok · 目录 $(du -sh "$BASE" | cut -f1)"
}

ocr() {
  say "开始 OCR（12 进程）"
  ${HOME}/miniconda3-py311/bin/python - <<'PY' 2>&1 | tee -a ${HOME}/_ocr_019.log
import json, os, pathlib, subprocess, sys, time
from multiprocessing import Pool

BASE = pathlib.Path("${HOME}/ocr_pdf")
OUT = pathlib.Path("${HOME}/ocr_txt")
LIST = pathlib.Path("${HOME}/_ocr_019_list.tsv")
SHARD = int(os.environ.get("SHARD", "12"))

rows = []
for ln in LIST.read_text(encoding="utf-8").splitlines():
    parts = ln.split("\t")
    if len(parts) >= 4:
        rows.append({"rel": parts[0], "sel": int(parts[2]), "pages": int(parts[3])})

#: 页区间不在清单里 —— 由 select 阶段的 worklist 决定；这里退化为「均匀取 sel 页」
def pick(pages: int, sel: int):
    if sel >= pages:
        return list(range(1, pages + 1))
    step = max(1, pages // sel)
    out, p = [], 1
    while len(out) < sel and p <= pages:
        out.append(p)
        p += step
    return out

def one(args):
    idx, r = args
    import numpy as np
    try:
        import pymupdf as fitz
        from rapidocr_onnxruntime import RapidOCR
        pdf = BASE / r["rel"]
        dst = OUT / (pdf.stem + ".txt")
        if dst.exists() and dst.stat().st_size > 200:
            return (idx, "skip", 0)
        if not pdf.is_file():
            return (idx, "missing", 0)
        ocr = RapidOCR()
        doc = fitz.open(pdf)
        want = pick(doc.page_count, r["sel"])
        parts = []
        for pno in want:
            pix = doc[pno - 1].get_pixmap(dpi=150)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            res, _ = ocr(arr)
            if res:
                parts.append("\n".join(x[1] for x in res))
        doc.close()
        dst.write_text("\n\n".join(parts), encoding="utf-8")
        return (idx, "ok", len(want))
    except Exception as e:
        return (idx, f"err:{type(e).__name__}", 0)

mine = [(i, r) for i, r in enumerate(rows) if i % SHARD == int(os.environ.get("ME", "0"))]
print(f"[shard {os.environ.get('ME','0')}] {len(mine)} 本", flush=True)
done = pages = 0
t0 = time.time()
with Pool(1) as _:
    for i, (idx, st, n) in enumerate(map(one, mine), 1):
        if st == "ok":
            done += 1; pages += n
        if i % 20 == 0 or st.startswith("err"):
            print(f"  [{i}/{len(mine)}] {st} · 完成 {done} · {pages} 页 · "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)
print(f"[shard {os.environ.get('ME','0')}] 结束 ok={done} pages={pages}", flush=True)
PY
  say "OCR 结束 · 产物 $(ls "$OUT" | wc -l) 个 txt"
}

case "${1:-all}" in
  download) dl ;;
  ocr) ocr ;;
  *) dl; ocr ;;
esac
say "DONE"
