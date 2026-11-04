"""IAI 准则 TXT → 按段号切条（通用版，支持 SAK EP 的 `1.1` 和 PSAK 71 的 `5.1.1`）。

处理要点
--------
1. **清掉每页水印**：`SAK IAI` / `ONLINE` / `HANYA UNTUK KEPERLUAN IAI` / 版权页脚
2. **砍掉开头版权声明**：从正文标题第一次出现处开始
3. 段号正则带 `re.M`（不加会一条都匹配不到，这个坑踩过）
4. 超长段按 2,500 字硬切（保留原段号 + `-N` 后缀，仍可溯源）

    py _extract_sak_std.py --txt <path> --cite "..." --out <jsonl> --merge <主表> 
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

#: 段号：`1.1` / `5.1.1` / `2.14A` / `1.5a`（编号后可跟句点再空格）
PARA = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3}){1,2}[A-Za-z]?)\.?\s+\S", re.M)
NOISE = re.compile(
    r"^(SAK IAI|ONLINE|HANYA UNTUK KEPERLUAN IAI|TIDAK UNTUK DIPERJUALBELIKAN|"
    r"Hak Cipta ©.*|Hak cipta dilindungi.*)$", re.I)
PAGENO = re.compile(r"^\d{1,4}$")
MIN, MAX = 120, 2500


def clean(text: str) -> str:
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or NOISE.match(s) or PAGENO.match(s):
            continue
        out.append(s)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", required=True)
    ap.add_argument("--cite", required=True)
    ap.add_argument("--year", default="2025")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", default="")
    ap.add_argument("--start-marker", default="", help="正文起点标记，从此处截断版权声明")
    a = ap.parse_args()

    raw = pathlib.Path(a.txt).read_text(encoding="utf-8", errors="replace")
    body = clean(raw)
    if a.start_marker:
        i = body.find(a.start_marker)
        if i > 0:
            body = body[i:]
    print(f"清洗后 {len(body):,} 字符")

    marks = [(m.start(), m.group(1)) for m in PARA.finditer(body)]
    print(f"段号 {len(marks)} 个")
    if len(marks) < 10:
        print("⚠️ 段号太少，退回按 1,500 字硬切")
        rows = []
        for j in range(0, len(body), 1500):
            seg = body[j:j + 1500].strip()
            if len(seg) >= MIN:
                rows.append({"pasal": f"§{j//1500+1}", "text_id": seg[:MAX], "chars": len(seg)})
    else:
        rows = []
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

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"citation": a.cite, "year": a.year, "bab": "",
                                 "pasal": r["pasal"], "text_id": r["text_id"],
                                 "chars": r["chars"], "source_pdf": pathlib.Path(a.txt).name,
                                 "page": 1}, ensure_ascii=False) + "\n")

    lens = sorted(r["chars"] for r in rows)
    frag = sum(1 for x in lens if x < 60)
    print(f"切出 {len(rows)} 条 · p10 {lens[len(lens)//10]} / p50 {lens[len(lens)//2]} / "
          f"p90 {lens[int(len(lens)*.9)]} · 碎片 {frag}")
    print(f"→ {out}")

    if a.merge:
        m = pathlib.Path(a.merge)
        base = m.parent / (m.stem + "_plus.jsonl")
        n = 0
        with open(base, "w", encoding="utf-8") as fh:
            for src in (m, out):
                for line in open(src, encoding="utf-8"):
                    if line.strip():
                        fh.write(line)
                        n += 1
        print(f"合并 → {n:,} 条 → {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
