# -*- coding: utf-8 -*-
"""扩充 instr_seed 池子（中文指令/对话）2026-11-15 00:20

用户要求：对话+指令占到 3%（36B 里 1.08B），池子不够就把中文高质量对话补进来。
现有 instr_seed 只有 0.21B → 从这些**中文**资产再造：
  · tech_debug_1500.jsonl（2.1 GB，中文技术排错对话）
  · master_sft.jsonl（15 MB，SFT 主表）
  · cot_zh_business_v1.jsonl（54 MB，中文业务推理）
  · api_gen/*.jsonl（205 MB，52 个 spec 的中文指令）
产物：corpus-v21/instr_seed2/instr_seed2-000.bin（uint16），目标 ~1.0B token
"""
from __future__ import annotations

import io
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/instr_seed2")
TARGET = 1_000_000_000
EOS = 1

SOURCES = [
    ("/root/autodl-tmp/sft/tech_debug_1500.jsonl", 0.55),
    ("/root/autodl-tmp/sft/master_sft.jsonl", 0.15),
    ("/root/autodl-tmp/sft/cot_zh_business_v1.jsonl", 0.15),
    ("/root/autodl-tmp/sft/api_gen", 0.15),
]


def iter_rows(path: str):
    p = pathlib.Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    for f in files:
        if not f.is_file():
            continue
        with io.open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                q = str(r.get("prompt") or r.get("question") or r.get("q") or "")
                a = str(r.get("answer") or r.get("response") or r.get("a") or "")
                if a:
                    yield q, a


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "instr_seed2-000.bin"
    total = 0
    seen: set = set()
    stats = {}
    with out.open("wb") as fo:
        for path, share in SOURCES:
            target = int(TARGET * share)
            got = dropped = 0
            for q, a in iter_rows(path):
                txt = (f"问：{q}\n答：{a}\n" if q else a + "\n")
                h = hash(txt[:400])
                if h in seen:
                    dropped += 1
                    continue
                seen.add(h)
                ids = tok.encode(txt).ids + [EOS]
                if len(ids) < 8 or len(ids) > 4000:
                    continue
                fo.write(np.asarray(ids, dtype=np.uint16).tobytes())
                got += len(ids)
                if got >= target:
                    break
            total += got
            stats[path.split("/")[-1]] = {"tokens": got, "dup": dropped}
            print(f"{path.split('/')[-1]:<28}{got/1e9:7.3f}B · 去重丢 {dropped:,}", flush=True)
            if total >= TARGET:
                break

    (OUT / "state.json").write_text(json.dumps(
        {"tokens": total, "shards": [out.name], "source": "tech_debug+master_sft+cot_zh+api_gen",
         "note": "中文指令/对话扩充池", "stats": stats}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n写出 {out} · {total/1e9:.3f}B · {out.stat().st_size/1024**3:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
