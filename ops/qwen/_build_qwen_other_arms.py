# -*- coding: utf-8 -*-
"""Build the math / translation / code-tool LoRA data for the Qwen2.5-1.5B
comfort project.  Runs on 002 (reads the already-cleaned V41/V41b/V32 mixes)
and writes instruction pairs for the generic Qwen LoRA trainer.

  e1 math        : V41 math mix (GSM8K train, math-think, vertical arithmetic,
                   logic) + GSM8K-CN gold.
  e4 translation : V41b pure translation domain (translation_v33 + english_v31).
  e5 code/tool   : V41 tool/code mix domain tags only (no replay).
"""
from __future__ import annotations

import collections
import json
import random

B = "/root/autodl-tmp/quality_new_experts"
OUT = "/root/autodl-tmp/qwen_comfort/data"
rng = random.Random(1337)


def load(p):
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if l:
            yield json.loads(l)


def write(rows, name):
    random.Random(1337).shuffle(rows)
    out = f"{OUT}/{name}"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"],
                                "tag": r["tag"], "group": r.get("group", "")}, ensure_ascii=False) + "\n")
    tags = collections.Counter(r["tag"] for r in rows)
    st = {"rows": len(rows), "answer_chars": sum(len(r["answer"]) for r in rows),
          "by_tag": dict(tags)}
    json.dump(st, open(out.replace(".jsonl", ".summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"wrote {out} rows={len(rows)} tags={dict(tags)} chars={st['answer_chars']}", flush=True)


# ---------------- e1 math ----------------
by_tag = collections.defaultdict(list)
for r in load(f"{B}/v41/v41_math_mix.jsonl"):
    by_tag[r.get("tag", "")].append(r)
print("math tags", {k: len(v) for k, v in by_tag.items()}, flush=True)
math_rows = []
for t, cap in (("gsm8k_train", 5000), ("ultradata_math_think", 2000), ("arith_vertical_v2", 1500),
               ("logic_train", 1000), ("arith_add", 500), ("arith_sub", 300),
               ("arith_mul", 300), ("arith_div", 300)):
    pool = by_tag.get(t, [])
    rng.shuffle(pool)
    math_rows += pool[:cap]
for r in load(f"{B}/reasoning/gsm8k_cn_train.gated.jsonl"):
    math_rows.append({"prompt": r["prompt"], "answer": r["answer"], "tag": "gsm8k_cn_train", "group": "domain"})
math_rows = math_rows[:12000]
# cap total at 32k by dropping the tail of the largest group if needed
print("math total", len(math_rows), flush=True)
write(math_rows, "qwen_e1_math.jsonl")

# ---------------- e4 translation ----------------
by_tag = collections.defaultdict(list)
for r in load(f"{B}/v41/v41b_mt_pure_domain.jsonl"):
    by_tag[r.get("tag", "")].append(r)
print("mt tags", {k: len(v) for k, v in by_tag.items()}, flush=True)
mt_rows = []
for t, cap in (("translation_v33", 5000), ("english_v31", 4000), ("translation", 323)):
    pool = by_tag.get(t, [])
    rng.shuffle(pool)
    mt_rows += pool[:cap]
print("mt total", len(mt_rows), flush=True)
write(mt_rows, "qwen_e4_translation.jsonl")

# ---------------- e5 code/tool ----------------
by_tag = collections.defaultdict(list)
for r in load(f"{B}/v41/v41_tool_code_mix.jsonl"):
    by_tag[r.get("tag", "")].append(r)
print("tool tags", {k: len(v) for k, v in by_tag.items()}, flush=True)
tool_rows = []
for t, cap in (("codetool_v1", 5000), ("codetool_v2_strict", 1500), ("dsh_agent_excerpt", 1000),
               ("ultradata_code_think", 800), ("code_exec", 800)):
    pool = by_tag.get(t, [])
    rng.shuffle(pool)
    tool_rows += pool[:cap]
print("tool total", len(tool_rows), flush=True)
write(tool_rows, "qwen_e5_code_tool.jsonl")
