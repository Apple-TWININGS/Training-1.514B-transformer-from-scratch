# -*- coding: utf-8 -*-
"""v8.11 的 API 蒸馏主体：把 api_gen 的 310,188 条清洗成 274,486 条

剔除（用户口径）：
  xiangyu（象屿）· nickel_smelting（镍铁）· customs_trade（印尼贸易/海关）
  id_regs（印尼法规）· company_policy（公司制度）· ind_lang（印尼语）
再加：人设词（陈深/老姚/千亿参数/万卡集群）逐行剔除；prompt 去重。

产物：/root/autodl-tmp/sft/v8_11_api.jsonl
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

D = pathlib.Path("/root/autodl-tmp/sft/api_gen")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_11_api.jsonl")
DROP = {"xiangyu", "nickel_smelting", "customs_trade", "id_regs", "company_policy", "ind_lang"}
PERSONA = re.compile(r"陈深|老姚|夜神月|千亿参数|万卡集群|黑框眼镜|恐龙睡衣")


def main() -> None:
    seen: set[str] = set()
    rows = []
    per: dict[str, int] = {}
    for f in sorted(D.glob("*.jsonl")):
        if f.stem in DROP:
            print(f"  跳过 {f.stem}")
            continue
        n = 0
        for line in f.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if len(q) < 2 or len(a) < 3:
                continue
            if PERSONA.search(q + a):
                continue
            h = hashlib.sha1(q.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            rows.append({"prompt": q, "answer": a, "tag": "api_" + f.stem})
            n += 1
        if n:
            per[f.stem] = n
            print(f"  {f.stem:26s} {n:>7d}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\n合计 {len(rows):,} 条 · {OUT.stat().st_size/1e6:.0f} MB → {OUT}")
    print("按块：" + " · ".join(f"{k} {v}" for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:8]))


if __name__ == "__main__":
    main()
