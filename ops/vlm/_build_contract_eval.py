# -*- coding: utf-8 -*-
"""Build contract-page OCR/field-extraction eval set (P1).

Renders real contract text pages (from .cache/contract_v2/contracts.jsonl) to A4 PNG
and extracts gold fields (parties / amount / dates / contract_no / clauses).

Usage (local, CPU):
  python ops/vlm/_build_contract_eval.py --out .cache/contract_eval --docs 12 --pages-per-doc 8
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / ".cache" / "contract_v2" / "contracts.jsonl"
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

W, H = 1000, 1414  # A4 @150dpi
MARGIN = 70
FONT_SIZE = 22
LINE_H = 34

DATE_RE = re.compile(r"(20\d{2})\s*[-年/.]\s*(\d{1,2})\s*[-月/.]\s*(\d{1,2})\s*日?")
CLAUSE_RE = re.compile(r"第\s*[一二三四五六七八九十百零0-9]+\s*条|Pasal\s*\d+")
NO_RE = re.compile(r"(?:合同编号|编号|No\.?|Nomor)\s*[:：]?\s*([A-Za-z0-9/\-_.]{4,40})")
AMOUNT_RE = re.compile(
    r"(?:[¥￥]\s?[\d,]+(?:\.\d+)?|(?:Rp|IDR|USD|CNY|RMB)\s?[\d.,]+|[\d,]{3,}(?:\.\d+)?\s*(?:元|万元|Rp|IDR|USD))",
    re.I,
)


def find_font():
    for p in FONT_CANDIDATES:
        if pathlib.Path(p).exists():
            return p
    raise SystemExit("no CJK font found")


def wrap(text: str, font, draw, max_w: int):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if draw.textlength(cur + ch, font=font) > max_w:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def render_page(text: str, font, out_path: pathlib.Path):
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    y = MARGIN
    for para in text.split("\n"):
        for line in wrap(para, font, d, W - 2 * MARGIN) if para else [""]:
            if y > H - MARGIN - LINE_H:
                break
            d.text((MARGIN, y), line, font=font, fill=(25, 25, 25))
            y += LINE_H
        else:
            continue
        break
    img.save(out_path, "PNG")


def split_pages(text: str, page_chars: int, pages_per_doc: int):
    text = re.sub(r"[ \t]+", " ", text)
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    pages, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 > page_chars and cur:
            pages.append(cur)
            cur = p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur:
        pages.append(cur)
    return pages[:pages_per_doc]


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\s\u3000,，.。:：;；()（）【】\[\]“”\"'、/\\-]", "", s)
    return s


def extract_gold(page: str, row: dict):
    gold = {"parties": [], "amount": [], "dates": [], "contract_no": [], "clauses": []}
    pg = norm(page)
    for party in str(row.get("parties") or "").replace("；", "/").split("/"):
        party = party.strip()
        if len(party) >= 3 and norm(party) in pg:
            gold["parties"].append(party)
    if row.get("amount") and norm(str(row["amount"])) in pg:
        gold["amount"].append(str(row["amount"]).strip())
    gold["dates"] = sorted({m.group(0).strip() for m in DATE_RE.finditer(page)})
    gold["contract_no"] = sorted({m.group(1).strip() for m in NO_RE.finditer(page)})
    seen = []
    for m in CLAUSE_RE.finditer(page):
        c = re.sub(r"\s+", "", m.group(0))
        if c not in seen:
            seen.append(c)
    gold["clauses"] = seen[:8]
    gold["lang"] = row.get("lang") or ""
    return gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / ".cache" / "contract_eval_1000"))
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--pages-per-doc", type=int, default=8)
    ap.add_argument("--page-chars", type=int, default=800)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(CONTRACTS, encoding="utf-8")]
    rnd = random.Random(20261214)
    # 中印各半
    zh = [r for r in rows if (r.get("lang") or "zh") in ("zh", "cn", "")]
    idn = [r for r in rows if (r.get("lang") or "") == "id"]
    rnd.shuffle(zh)
    rnd.shuffle(idn)
    half = max(2, a.docs // 2)
    picked = zh[: a.docs - half] + idn[:half]
    rnd.shuffle(picked)

    font_path = find_font()
    font = ImageFont.truetype(font_path, FONT_SIZE)
    gold_path = out / "gold.jsonl"
    n_pages = 0
    with open(gold_path, "w", encoding="utf-8") as f:
        for row in picked:
            pages = split_pages(row["text"], a.page_chars, a.pages_per_doc)
            for i, page in enumerate(pages):
                name = f"{row['doc_id']}_{i:02d}.png"
                render_page(page, font, out / "pages" / name)
                g = extract_gold(page, row)
                f.write(json.dumps({"image": f"pages/{name}", "doc_id": row["doc_id"],
                                    "title": row.get("title", ""), "gold": g,
                                    "page_text": page}, ensure_ascii=False) + "\n")
                n_pages += 1
    print(f"docs={len(picked)} pages={n_pages} out={out} font={font_path}")


if __name__ == "__main__":
    main()
