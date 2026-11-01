# -*- coding: utf-8 -*-
"""探查：正确 pdf_url 的可下载性与 pymupdf 文本层质量。"""
import json
import urllib.request
import urllib.error

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
U = "https://assets.openstax.org/oscms-prodcms/media/documents/chemistry-2e_-_WEB.pdf"

try:
    req = urllib.request.Request(U, headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        print("status", r.status, "len", r.headers.get("Content-Length"), "type", r.headers.get("Content-Type"))
        blob = r.read(4 * 1024 * 1024)
    print("got MB", round(len(blob) / 1e6, 2), "head", blob[:8])
except urllib.error.HTTPError as e:
    print("HTTPError", e.code, U)

try:
    import fitz  # pymupdf
    print("pymupdf", fitz.__doc__)
except Exception as e:
    print("no pymupdf:", e)
