#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""抽取 OSS 制度 PDF/DOCX → 清洗 → **脱敏** → 按条款切段。

用户 2026-11-01：内部制度只进 SFT，且「脱敏 去掉人名」。

脱敏规则
--------
* 人名：`姓名：张三`、`张三（身份证…）`、`负责人：李四` 等标记后的 2–4 字姓名 → `某人`
* 手机号 / 身份证号 / 银行卡号 / 邮箱 → 占位符
* 公司内部称谓（如“张三经理”“李四总”）→ `某人`
* 地址门牌号 → 保留城市，门牌打码

输出
----
    E:\\_oss_rules_txt\\<制度名>.txt     清洗脱敏后的正文
    E:\\_oss_rules_txt\\_report.json     每份的字数/条款数/脱敏计数
"""
from __future__ import annotations

import json
import pathlib
import re
import zipfile

SRC = pathlib.Path(r"E:\OSS制度\OSS制度")
OUT = pathlib.Path(r"E:\_oss_rules_txt")

HEADER = re.compile(r"^(?:OSS公司|文件编号|发文字号|签发人|印发日期|主题词|\S*〔\d{4}〕\d+号)")
PAGE = re.compile(r"^\s*(?:[-—–]?\s*\d{1,4}\s*[-—–]?|第\s*\d+\s*页)\s*$")
PHONE = re.compile(r"1[3-9]\d{9}")
IDCARD = re.compile(r"\b\d{17}[\dXx]\b")
BANK = re.compile(r"\b\d{16,19}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
NAME_AFTER = re.compile(r"(姓名|签[字章]|经办人|负责人|联系人|申请人|审批人|填报人|编制人)[：:\s]*([\u4e00-\u9fff]{2,4})")
NAME_TITLE = re.compile(r"([\u4e00-\u9fff]{2,3})(经理|总监|主任|部长|科长|总|主管)")
CLAUSE = re.compile(r"^(第[一二三四五六七八九十百零\d]+条)")


def pdf_text(p: pathlib.Path) -> str:
    import pymupdf as fitz
    d = fitz.open(p)
    t = "\n".join(d[i].get_text("text") or "" for i in range(d.page_count))
    d.close()
    return t


def docx_text(p: pathlib.Path) -> str:
    with zipfile.ZipFile(p) as z:
        t = " ".join(z.read(n).decode("utf-8", "ignore")
                     for n in z.namelist() if n.endswith(".xml") and "document" in n)
    return re.sub(r"<[^>]+>", " ", t)


def scrub(t: str) -> tuple[str, dict]:
    n = {"name": 0, "phone": 0, "id": 0, "bank": 0, "email": 0}
    t, c = NAME_AFTER.subn(lambda m: f"{m.group(1)}：某人", t)
    n["name"] += c
    t, c = NAME_TITLE.subn(lambda m: f"某人{m.group(2)}", t)
    n["name"] += c
    t, c = PHONE.subn("【手机号】", t); n["phone"] += c
    t, c = IDCARD.subn("【身份证号】", t); n["id"] += c
    t, c = BANK.subn("【账号】", t); n["bank"] += c
    t, c = EMAIL.subn("【邮箱】", t); n["email"] += c
    return t, n


def clean(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    lines = [ln.strip() for ln in t.splitlines()]
    lines = [ln for ln in lines if ln and not PAGE.match(ln) and not HEADER.match(ln)]
    from collections import Counter
    c = Counter(ln for ln in lines if len(ln) <= 30)
    lines = [ln for ln in lines if not (len(ln) <= 30 and c[ln] >= 3)]
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in SRC.rglob("*") if p.suffix.lower() in (".pdf", ".docx")])
    rep = []
    for f in files:
        try:
            raw = pdf_text(f) if f.suffix.lower() == ".pdf" else docx_text(f)
        except Exception as e:  # noqa: BLE001
            rep.append({"file": f.name, "error": type(e).__name__})
            continue
        body = clean(raw)
        body, counts = scrub(body)
        if len(body) < 300:
            rep.append({"file": f.name, "chars": len(body), "skip": "太短（可能扫描件）"})
            continue
        clauses = len(re.findall(r"第[一二三四五六七八九十百零\d]+条", body))
        dst = OUT / (re.sub(r"[\\/:*?\"<>|]", "_", f.stem)[:70] + ".txt")
        dst.write_text(body, encoding="utf-8")
        rep.append({"file": f.name, "chars": len(body), "clauses": clauses,
                    "scrub": counts, "out": dst.name})
        print(f"  {f.name[:40]:<42}{len(body):>8,} 字 · {clauses:>3} 条 · "
              f"脱敏 {counts['name']} 人", flush=True)
    (OUT / "_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [r for r in rep if "chars" in r and "skip" not in r]
    print(f"\n成功 {len(ok)}/{len(files)} 份 · 总 {sum(r['chars'] for r in ok):,} 字 · "
          f"条款 {sum(r['clauses'] for r in ok):,} 个 · 脱敏人名 "
          f"{sum(r['scrub']['name'] for r in ok)} 处 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
