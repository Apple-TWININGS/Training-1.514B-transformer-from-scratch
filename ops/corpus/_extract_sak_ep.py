"""SAK EP（印尼私营实体会计准则）全文 → 按 paragraf 切条，并入印尼语料。

文档特征
--------
· IAI 官方发布，2025-01-01 生效，`STANDAR AKUNTANSI KEUANGAN ENTITAS PRIVAT`
· IFRS 式段落编号（`1.1` `2.3`）+ 章节名（`Pendahuluan` / `Ruang Lingkup` / `Pengakuan`）
· **每页带 `SAK IAI ONLINE` 水印和版权页脚，必须清掉**，否则会污染语料

    py _extract_sak_ep.py
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

SRC = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\SAK-KPMG\722283728-SAK-EP-1.txt")
OUT = pathlib.Path(r"D:\_work\id_regs\sak_ep.jsonl")
CITATION = "SAK EP (Standar Akuntansi Keuangan Entitas Privat, IAI, efektif 2025-01-01)"
#: 真实格式：`1.1. ` `2.14A. `（编号后跟句点再空格），还有 `1.5a.` 这种字母后缀
#: **必须带 re.M**，否则 `^` 只匹配整串开头（这个坑踩了两次）
PARA = re.compile(r"^\s*(\d{1,2}\.\d{1,3}[A-Za-z]?)\.?\s+(.+)$", re.M)
BAB = re.compile(r"^\s*(BAB\s+[IVXLC\d]+)\b[^\n]{0,80}$", re.M)
SEC = re.compile(r"^\s*(PENDAHULUAN|RUANG LINGKUP|PENGERTIAN|PENGAKUAN|PENGUKURAN|"
                 r"PENYAJIAN|PENGUNGKAPAN|DEFINISI|TUJUAN|KERANGKA|LAMPIRAN)\b", re.M)
MIN, MAX = 120, 2500

#: 水印/版权噪声
NOISE = re.compile(r"^(SAK IAI|ONLINE|HANYA UNTUK KEPERLUAN IAI|TIDAK UNTUK DIPERJUALBELIKAN|"
                   r"Hak Cipta ©.*|Hak cipta dilindungi.*)$")


def main() -> int:
    text = SRC.read_text(encoding="utf-8", errors="replace")
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or NOISE.match(s):
            continue
        if re.fullmatch(r"\d{1,4}", s):          #: 纯页码
            continue
        lines.append(s)
    body = "\n".join(lines)
    #: 砍掉前半部分版权声明：从 "STANDAR AKUNTANSI KEUANGAN" 第二次出现处开始
    idx = body.find("ENTITAS PRIVAT")
    if idx > 0:
        body = body[idx:]

    #: 按段号切
    marks = [(m.start(), m.group(1)) for m in PARA.finditer(body)]
    print(f"找到段号 {len(marks)} 个")
    rows = []
    if len(marks) < 10:
        seg = body
        for j in range(0, len(seg), 1500):
            piece = seg[j:j + 1500].strip()
            if len(piece) >= MIN:
                rows.append({"pasal": f"§{j//1500+1}", "text_id": piece[:MAX], "chars": len(piece)})
    else:
        for i, (pos, num) in enumerate(marks):
            end = marks[i + 1][0] if i + 1 < len(marks) else len(body)
            seg = body[pos:end].strip()
            if len(seg) < MIN:
                continue
            pieces = [seg] if len(seg) <= MAX else \
                     [seg[k:k + MAX] for k in range(0, len(seg), MAX - 200)]
            for j, piece in enumerate(pieces, 1):
                rows.append({"pasal": num + (f"-{j}" if len(pieces) > 1 else ""),
                             "text_id": piece.strip()[:MAX], "chars": len(piece.strip())})

    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            rec = {"citation": CITATION, "year": "2025", "bab": "",
                   "pasal": r["pasal"], "text_id": r["text_id"], "chars": r["chars"],
                   "source_pdf": SRC.name, "page": 1}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lens = sorted(r["chars"] for r in rows)
    print(f"切出 {len(rows)} 条 · p10 {lens[len(lens)//10]} / p50 {lens[len(lens)//2]} / p90 {lens[int(len(lens)*.9)]}")
    frag = sum(1 for x in lens if x < 60)
    print(f"  碎片(<60字) {frag} 条 ({frag/len(rows)*100:.1f}%)")
    print(f"→ {OUT}")

    #: 并入主表
    main_f = pathlib.Path(r"D:\_work\id_regs\id_regs_v4.jsonl")
    merged = pathlib.Path(r"D:\_work\id_regs\id_regs_v5.jsonl")
    n = 0
    with open(merged, "w", encoding="utf-8") as fh:
        for p in (main_f, OUT):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    fh.write(line)
                    n += 1
    print(f"合并 → {n:,} 条 → {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
