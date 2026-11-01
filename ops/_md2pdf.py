# -*- coding: utf-8 -*-
"""把 `docs/dreams.md` 转成 HTML 再用 Edge headless 打成 PDF。

为什么要绕这一圈：本机**没有 pandoc**（只有 Edge）⇒
    MD →（markdown 库）→ HTML →（`msedge --headless --print-to-pdf`）→ PDF
HTML 也一并留下：它是**自包含**的（图片用相对路径 `img/NN.png`），在浏览器里直接能看。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOCS = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs")
MD = DOCS / "dreams.md"
HTML = DOCS / "dreams.html"
PDF = DOCS / "dreams.pdf"
EDGE = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

try:
    import markdown
except ImportError:
    print("装 markdown 库（纯 python，很小）…")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "markdown"], check=True)
    import markdown

body = markdown.markdown(
    MD.read_text(encoding="utf-8"),
    extensions=["tables", "fenced_code", "sane_lists"],
)

#: ⚠️ Edge headless 默认**不允许 file:// 页面加载本地图片**（PDF 里图片位置是空的）。
#:    第一版只加了 `--headless=new`，PDF 421KB —— 而图片有 1.4MB ⇒ 一眼就看出没进去。
#:    ⇒ 把图片**内联成 base64 data URI**，HTML 自包含，跟浏览器/权限都无关。
import base64
import mimetypes
import re

def inline(m: re.Match) -> str:
    rel = m.group(1)
    p = (DOCS / rel).resolve()
    if not p.is_file():
        print(f"  ⚠️ 图片不在：{p}")
        return m.group(0)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f'src="data:{mime};base64,{b64}"'

n_img = len(re.findall(r'src="(dreams/img/[^"]+)"', body))
body = re.sub(r'src="(dreams/img/[^"]+)"', inline, body)
print(f"  内联图片 {n_img} 张")
CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 10.5pt;
       line-height: 1.65; color: #1a1a1a; max-width: 190mm; margin: 0 auto; }
h1 { font-size: 20pt; border-bottom: 3px solid #2b6cb0; padding-bottom: 6px; }
h2 { font-size: 14pt; margin-top: 22px; border-left: 5px solid #2b6cb0; padding-left: 8px; }
h3 { font-size: 12pt; margin-top: 16px; color: #2b6cb0; }
blockquote { border-left: 4px solid #cbd5e0; margin: 10px 0; padding: 6px 12px;
             background: #f7fafc; color: #444; font-size: 9.5pt; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.5pt; }
th, td { border: 1px solid #cbd5e0; padding: 4px 8px; text-align: left; }
th { background: #ebf4ff; }
code { background: #edf2f7; padding: 1px 4px; border-radius: 3px; font-size: 9pt; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 18px 0; }
img { max-width: 100%; border: 1px solid #e2e8f0; margin: 6px 0; }
"""
HTML.write_text(
    f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>园长手记：34 个模型的梦想问卷</title><style>{CSS}</style></head>
<body>{body}</body></html>""",
    encoding="utf-8",
)
print(f"✓ HTML: {HTML} ({HTML.stat().st_size/1024:.1f} KB)")

if not EDGE.is_file():
    print(f"✗ 找不到 Edge: {EDGE}")
    raise SystemExit(1)
for flag in ("--headless=new", "--headless"):
    cmd = [str(EDGE), flag, "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", f"--print-to-pdf={PDF}", HTML.as_uri()]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    if PDF.is_file() and PDF.stat().st_size > 5000:
        print(f"✓ PDF : {PDF} ({PDF.stat().st_size/1024:.0f} KB) · 用 {flag}")
        break
    print(f"  {flag} 没成：rc={r.returncode} {r.stderr[-200:] if r.stderr else ''}")
else:
    print("✗ PDF 生成失败")
    raise SystemExit(1)
