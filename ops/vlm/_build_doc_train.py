# -*- coding: utf-8 -*-
"""Build synthetic contract pages + JSON field answers for P2 projector/LoRA training."""
from __future__ import annotations

import json
import pathlib
import random
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / ".cache" / "contract_v2" / "contracts.jsonl"
EVAL_DOCS = {"56", "66", "68", "85", "95", "96", "97", "100", "103", "104", "106"}
OUT = ROOT / ".cache" / "doc_train"
W, H = 1000, 1414
MARGIN = 70
FONT_SIZE = 22
LINE_H = 34

PROMPT = ("问：从这张合同页图片中抽取甲乙方名称、金额、日期、合同编号、条款号，"
          '只输出 JSON（形如 {"parties":[],"amount":[],"dates":[],"contract_no":[],"clauses":[]}），不要解释。\n答：')
DATE_RE = re.compile(r"20\d{2}\s*[-年/.]\s*\d{1,2}\s*[-月/.]\s*\d{1,2}\s*日?")
CLAUSE_RE = re.compile(r"第\s*[一二三四五六七八九十百零0-9]+\s*条|Pasal\s*\d+")
NO_RE = re.compile(r"(?:合同编号|编号|No\.?|Nomor)\s*[:：]?\s*([A-Za-z0-9/\-_.]{4,40})")
FONT = r"C:\Windows\Fonts\msyh.ttc"


def norm(s: str) -> str:
    return re.sub(r"[\s\u3000,，.。:：;；()（）【】\[\]“”\"'、/\\\-_]", "", str(s).lower())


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
    return gold


def wrap(text, font, draw, max_w):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur); cur = ""
            continue
        if draw.textlength(cur + ch, font=font) > max_w:
            lines.append(cur); cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def render(text, font, path):
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    y = MARGIN
    for para in text.split("\n"):
        for line in (wrap(para, font, d, W - 2 * MARGIN) if para else [""]):
            if y > H - MARGIN - LINE_H:
                break
            d.text((MARGIN, y), line, font=font, fill=(25, 25, 25))
            y += LINE_H
        else:
            continue
        break
    if random.random() < 0.35:
        img = img.rotate(random.uniform(-1.2, 1.2), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        img = img.crop((0, 0, W, H))
    img.save(path, "JPEG", quality=88)


def split_pages(text, page_chars, max_pages):
    paras = [p.strip() for p in re.sub(r"[ \t]+", " ", text).split("\n") if p.strip()]
    pages, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 > page_chars and cur:
            pages.append(cur); cur = p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur:
        pages.append(cur)
    return pages[:max_pages]


def main():
    random.seed(20261215)
    (OUT / "pages").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(CONTRACTS, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if str(r.get("doc_id")) not in EVAL_DOCS]
    random.shuffle(rows)
    font = ImageFont.truetype(FONT, FONT_SIZE)
    n = 0
    with open(OUT / "train.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            pages = split_pages(row["text"], 800, 40)
            for i, page in enumerate(pages):
                if n >= 500:
                    break
                name = f"{row['doc_id']}_{i:02d}.jpg"
                render(page, font, OUT / "pages" / name)
                gold = extract_gold(page, row)
                if not any(gold[k] for k in ("parties", "amount", "dates", "contract_no", "clauses")):
                    (OUT / "pages" / name).unlink(missing_ok=True)
                    continue
                ans = json.dumps(gold, ensure_ascii=False, separators=(",", ":"))
                f.write(json.dumps({"image": f"pages/{name}", "prompt": PROMPT, "answer": ans,
                                    "gold": gold}, ensure_ascii=False) + "\n")
                n += 1
            if n >= 500:
                break
    print("pages", n, "out", OUT)


if __name__ == "__main__":
    main()
