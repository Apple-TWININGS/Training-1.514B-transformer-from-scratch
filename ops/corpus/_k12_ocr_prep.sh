#!/bin/bash
# 010 上：把 22 本扫描版 K12 教材铺平成符号链接目录 + 生成 OCR worklist，并检查依赖。
set -u
PDFROOT=/root/autodl-tmp/from-051/k12-task/pdf
OUT=/root/autodl-tmp/k12_out
FLAT=/root/autodl-tmp/k12_pdf_flat
PY=/root/miniconda3/bin/python

mkdir -p "$FLAT"
rm -f "$FLAT"/*.pdf

$PY - "$PDFROOT" "$OUT" "$FLAT" <<'PY'
import csv, json, pathlib, sys
pdfroot = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); flat = pathlib.Path(sys.argv[3])
rows = [json.loads(l) for l in (out / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
todo = [r for r in rows if r["verdict"] in ("scanned", "partial", "error")]
print(f"待 OCR 书 {len(todo)} 本")
wl = []
for r in todo:
    src = pathlib.Path(r["file"])
    if not src.is_file():
        print("  缺文件", src); continue
    link = flat / src.name
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(src)
    n = int(r.get("pages") or 0)
    wl.append({"path": str(src), "title": r["title"], "tier": "K12",
               "selected": f"1-{n}", "sel_pages": n})
with open(flat / "_ocr_worklist.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "title", "tier", "selected", "sel_pages"])
    w.writeheader(); w.writerows(wl)
print(f"worklist {len(wl)} 本 · 共 {sum(x['sel_pages'] for x in wl):,} 页")
PY

echo '---- 符号链接 ----'
ls "$FLAT" | head -5; ls "$FLAT"/*.pdf 2>/dev/null | wc -l

echo '---- 依赖检查 ----'
$PY - <<'PY'
for mod in ("pymupdf", "numpy", "rapidocr_onnxruntime"):
    try:
        m = __import__(mod)
        print(f"  {mod:<22} ok {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  {mod:<22} 缺：{type(e).__name__}: {e}")
PY

echo '---- 盘 ----'
df -BG /root/autodl-tmp | tail -1
