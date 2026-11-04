#!/bin/bash
#: 019 上的环境自检 + 安装 OCR 依赖
echo "== GPU（应无卡）=="
nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -2
echo "== python =="
/root/miniconda3-py311/bin/python -V
echo "== 依赖 =="
/root/miniconda3-py311/bin/python - <<'PY'
mods = []
for m in ("rapidocr_onnxruntime", "fitz", "numpy", "pymupdf"):
    try:
        __import__(m)
        mods.append((m, "ok"))
    except Exception as e:
        mods.append((m, f"缺 {type(e).__name__}"))
for m, s in mods:
    print(f"  {m:22s} {s}")
PY
echo "== 盘 =="
df -h /root/autodl-tmp | tail -1
echo "== 核数 =="
nproc
