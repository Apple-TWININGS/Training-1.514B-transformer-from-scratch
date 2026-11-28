# -*- coding: utf-8 -*-
"""v8.3+补课 的『工具补课 14k』数据包重建（2026-11-28）。

来源：/root/autodl-tmp/sft/_tech/ 的 tool 块（v8.3 era）：
  tool.jsonl 1,500 + tool_args.jsonl 7,000 + tool_multistep.jsonl 5,999 = 14,499
再与当前 chatfix 主线数据拼成 100% 基座训练集：
  ladder_chatfix_b100.jsonl 122,667 + 补课 14,499（去重）
"""
from __future__ import annotations

import hashlib
import json
import pathlib

ROOT = pathlib.Path("/root/autodl-tmp")
TECH = ROOT / "sft/_tech"
OUT = ROOT / "ladder_toolpatch_v83.jsonl"
PATCH = ROOT / "tool_patch_v83_14k.jsonl"


def read(p):
    rows = []
    for line in pathlib.Path(p).open(encoding="utf-8", errors="ignore"):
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
            rows.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or "tool_patch")})
    return rows


def main() -> int:
    patch = []
    for name in ("tool.jsonl", "tool_args.jsonl", "tool_multistep.jsonl"):
        rows = read(TECH / name)
        for r in rows:
            r["tag"] = "tool_patch_" + name.replace(".jsonl", "")
        patch += rows
        print(name, len(rows))
    PATCH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in patch), encoding="utf-8")

    chat = read(ROOT / "ladder_chatfix_b100.jsonl")
    seen = set()
    for r in chat:
        seen.add(hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest())
    add = []
    for r in patch:
        k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        add.append(r)
    rows = chat + add
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    steps = round(len(chat) * 514 / 8192 + len(add) * 257 / 8192)
    pathlib.Path(ROOT / "_toolpatch_steps.txt").write_text(str(steps), encoding="utf-8")
    print("patch:", len(patch), "| added:", len(add), "| total rows:", len(rows), "| steps:", steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
