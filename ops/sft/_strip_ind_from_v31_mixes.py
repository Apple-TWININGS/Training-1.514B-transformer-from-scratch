# -*- coding: utf-8 -*-
"""Remove Indonesian (`e_ind_lang`) replay rows from the V31/V32 mixes (runs on 002).

Indonesian is not a target language for the V31/V32 arms: the new English/
translation data is zh<->en only.  The only Indonesian in the mixes is the
SFT-10.2 replay bucket `e_ind_lang` (5,165 rows in SFT-10.2) that leaked into
`replay:knowledge`; drop every row whose tag contains `ind_lang`.

Usage (on 002):
    python ops/sft/_strip_ind_from_v31_mixes.py
"""
from __future__ import annotations

import collections
import json
import pathlib

QNE = pathlib.Path("/root/autodl-tmp/quality_new_experts")
MIXES = [
    "reasoning_v31_knowledge_mix.jsonl",
    "reasoning_v31_logic_math_mix.jsonl",
    "reasoning_v31_english_mix.jsonl",
    "reasoning_v31_fmt_mix.jsonl",
    "reasoning_v32_agent_code_mix.jsonl",
]


def main() -> int:
    summary = {}
    for fn in MIXES:
        p = QNE / fn
        if not p.is_file():
            print("missing", p)
            continue
        bak = QNE / fn.replace(".jsonl", ".with_ind_backup.jsonl")
        if not bak.exists():
            bak.write_bytes(p.read_bytes())
        kept = dropped = 0
        chars_dropped = 0
        tmp = p.with_suffix(".noid.tmp")
        with p.open(encoding="utf-8") as f, tmp.open("w", encoding="utf-8", newline="\n") as g:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if "ind_lang" in str(r.get("tag", "")):
                    dropped += 1
                    chars_dropped += len(str(r.get("prompt", ""))) + len(str(r.get("answer", "")))
                    continue
                g.write(line)
                kept += 1
        tmp.replace(p)
        summary[fn] = {"kept": kept, "dropped_ind_lang": dropped,
                       "backup": str(bak), "chars_dropped": chars_dropped}
        print(fn, summary[fn], flush=True)
    (QNE / "_v31_strip_ind_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
