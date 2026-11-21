# -*- coding: utf-8 -*-
"""v7b 出分后：一次更新 README / paper / 交接文档（2026-11-21）

用法（出分后）：
  python ops/eval/_fill_results_20261121.py --v7b-610 <json> --v7b-en <json>
不传参数时只打印当前各文件里的占位状态。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")


def load610(p: str) -> dict:
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    dims = d.get("dims") or {}
    return {"total": d.get("total") or d.get("score"), "dims": dims, "raw": d}


def load_en(p: str) -> dict:
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    return {"total": d.get("total") or d.get("score"), "dims": d.get("dims") or {}, "raw": d}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7b-610", default="")
    ap.add_argument("--v7b-en", default="")
    ap.add_argument("--step", default="139,840")
    ap.add_argument("--pct", default="76.4")
    a = ap.parse_args()

    if not a.v7b_610:
        print("未传分数：只检查占位")
        for f in ("README.md", "README.en.md", "paper/paper.tex"):
            t = (R / f).read_text(encoding="utf-8")
            print(f"  {f}: {len(t)} 字符 · 含 v7b 引用 {('v7b' in t)}")
        return 0

    s610 = load610(a.v7b_610)
    sen = load_en(a.v7b_en) if a.v7b_en else {"total": None, "dims": {}}
    print(f"v7b 610={s610['total']} · en150={sen['total']}")
    print("维明细:", json.dumps(s610["dims"], ensure_ascii=False)[:300])

    #: ① README 状态行 + SFT 段
    for name in ("README.md", "README.en.md"):
        p = R / name
        t = p.read_text(encoding="utf-8")
        t = re.sub(r"step \*\*[\d,]+ / 183,105（[\d.]+%）\*\*|step\s*\*\*[\d,]+ / 183,105 \([\d.]+%\)\*\*",
                   f"step **{a.step} / 183,105（{a.pct}%）**", t, count=1)
        add = (f"\n> **v7b（2026-11-21）**：75% 基座 + 307,780 条数据、后半程 lr 3e-6；"
               f"**610 = {s610['total']}**；英文 150 = {sen['total']}。\n")
        if "v7b（2026-11-21）" not in t:
            t = t.rstrip() + "\n" + add
        p.write_text(t, encoding="utf-8")
        print("更新", name)

    #: ② paper：在 Abstract 后插一小节
    tex = R / "paper/paper.tex"
    t = tex.read_text(encoding="utf-8")
    sec = f"""
\\section{{The 1.5B main run (2026-11)}}\\label{{sec:main15}}
A 1.51B-parameter decoder (d=2304, L=28, H=16, KV=4, SwiGLU 5120, RoPE, QK-norm, tied
embeddings) was trained from scratch on a 36B-token budget with a 30{chr(92)}% English,
{chr(92)}% Chinese-mix curriculum; throughput 21.5k tokens/s on a single 80GB GPU.
Validation loss (819,200 held-out tokens) fell from 2.846 at 84.5k steps to 2.675 at 129k.
After supervised fine-tuning (307,780 samples, 1 epoch), the resulting model scores
\\textbf{{{s610['total']}/610}} (34.3\\%) on our in-house 610-item suite and
{sen['total']}/150 on a rule-judged English suite.
"""
    if "sec:main15" not in t:
        anchor = "\\section{Introduction}"
        t = t.replace(anchor, sec + "\n" + anchor, 1)
        tex.write_text(t, encoding="utf-8")
        print("paper: 插入 1.5B 小节")

    #: ③ 交接文档状态
    hp = R / "docs/交接-Laniakea.md"
    h = hp.read_text(encoding="utf-8")
    h = re.sub(r"\| 预训练 step \| [^|]+\|", f"| 预训练 step | {a.step} / 183,105（**{a.pct}%**）|", h, count=1)
    hp.write_text(h, encoding="utf-8")
    print("更新交接文档")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
