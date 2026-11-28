# -*- coding: utf-8 -*-
"""加料 v2：把 V4/V9（v8_15_plus）与 API 原生工具/COT 池并进工具-cot 大数据集。

来源：
  - /root/autodl-tmp/sft021/v8_15_plus.jsonl       → tech_tool / tool* / cot*
  - /root/autodl-tmp/sft/v8_11_api.jsonl           → api_tool* / api_cot_zh
  - /root/autodl-tmp/sft021/v11_add_tool5k.jsonl   → tool
  - /root/autodl-tmp/ladder_tool_cot_heavy.jsonl   → 当前合并集（chatfix + tool×2 + V11 工具/COT）
输出 /root/autodl-tmp/ladder_toolcot_v2.jsonl 与步数。
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib

ROOT = pathlib.Path("/root/autodl-tmp")
TOOL_CAP = 9000     # 新增工具样本上限
COT_CAP = 8000      # 新增 COT 样本上限


def want_tool(tag: str) -> bool:
    t = tag.lower()
    return "tool" in t and "no_tool" not in t


def want_cot(tag: str) -> bool:
    return "cot" in tag.lower()


def main() -> int:
    base = []
    for line in (ROOT / "ladder_tool_cot_heavy.jsonl").open(encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            base.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or "row")})

    seen = set()
    for r in base:
        seen.add(hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest())

    added = []
    stat = collections.Counter()
    for f, label in [
        ("sft021/v8_15_plus.jsonl", "v815"),
        ("sft/v8_11_api.jsonl", "api"),
        ("sft021/v11_add_tool5k.jsonl", "v11"),
    ]:
        p = ROOT / f
        if not p.exists():
            print("MISSING", p)
            continue
        for line in p.open(encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            t = str(r.get("tag") or "?")
            if want_tool(t):
                kind = "tool"
            elif want_cot(t):
                kind = "cot"
            else:
                continue
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if not (q and a):
                continue
            k = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
            if k in seen:
                continue
            n = sum(v for kk, v in stat.items() if kk.endswith("_" + kind))
            if kind == "tool" and n >= TOOL_CAP:
                continue
            if kind == "cot" and n >= COT_CAP:
                continue
            seen.add(k)
            added.append({"prompt": q, "answer": a, "tag": f"old_{label}_{kind}"})
            stat[f"{label}_{kind}"] += 1
        print(f, dict((k, v) for k, v in stat.items() if k.startswith(label)))

    rows = base + added
    out = ROOT / "ladder_toolcot_v2.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    # 粗估 token：chatfix 行均值 ~514，tool 行 ~250，cot 行 ~500
    steps = 10000
    (ROOT / "_toolcot_v2_steps.txt").write_text(str(steps), encoding="utf-8")
    print("base:", len(base), "added:", len(added), "rows:", len(rows), "steps:", steps)
    print("added stat:", stat.most_common(10))
    print("total tags:", collections.Counter(r["tag"] for r in rows).most_common(6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
