# -*- coding: utf-8 -*-
"""Add the 500M-era S16 persona SFT + 陈深 character card to the e2 arm (v3).

Sources
-------
  .cache/qwen_data/qwen_e2b_chenshen_clean.jsonl   e2b (850 rows, v2 audit)
  docs/sft/n336_s16.json                           S16 SFT (1,512 rows)
  E:/DEEPSEEK/_persona-chenshen/persona.chenshen.json  character card (mes_example)

S16 is not 100% persona: 1,063 Q&A (212 identity) + 234 continuations + 106
code + 102 tool-JSON + 7 other.  The code/JSON rows are left for e5; e2 gets
the Q&A + continuation rows with the "问：" / "答：" wrappers stripped.
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
QD = ROOT / ".cache" / "qwen_data"
S16 = ROOT / "docs" / "sft" / "n336_s16.json"
CARD = pathlib.Path("E:/DEEPSEEK/_persona-chenshen/persona.chenshen.json")


def h(s):
    return __import__("hashlib").md5(s.encode("utf-8")).hexdigest()


def clean_s16_prompt(p: str) -> str:
    p = str(p).strip()
    p = re.sub(r"^问[:：]\s*", "", p)
    p = re.sub(r"\s*答[:：]\s*$", "", p)
    return p.strip()


def is_code_or_json(p: str) -> bool:
    return ("用 Python" in p or "用 Go" in p or "只给代码" in p or "JSON" in p)


def main() -> int:
    e2 = [json.loads(l) for l in (QD / "qwen_e2b_chenshen_clean.jsonl").open(encoding="utf-8") if l.strip()]
    seen = {h(r["answer"]) for r in e2}
    out = [dict(r, arm="e2c") for r in e2]

    s16 = json.load(S16.open(encoding="utf-8"))["sft"]
    skip_code = skip_dup = added_s16 = 0
    kinds = collections.Counter()
    for r in s16:
        p = str(r.get("prompt", ""))
        a = str(r.get("answer", "")).strip()
        if is_code_or_json(p):
            skip_code += 1
            continue
        k = h(a)
        if k in seen:
            skip_dup += 1
            continue
        seen.add(k)
        kinds[r.get("kind", "(none)")] += 1
        out.append({"prompt": clean_s16_prompt(p), "answer": a, "tag": "s16_persona",
                    "arm": "e2c", "source": "n336_s16.json", "kind": r.get("kind", "")})
        added_s16 += 1
    print(f"S16 rows={len(s16)} skip_code_json={skip_code} dup={skip_dup} added={added_s16} kinds={dict(kinds)}", flush=True)

    # character card dialogue examples
    n_card = 0
    if CARD.exists():
        card = json.load(CARD.open(encoding="utf-8"))["data"]
        blocks = re.split(r"<START>\s*", str(card.get("mes_example", "")))
        for b in blocks:
            lines = [x.strip() for x in b.splitlines() if x.strip()]
            user_lines, char_lines, cur = [], [], None
            for ln in lines:
                if ln.startswith("{{user}}:"):
                    cur = "u"
                    user_lines.append(ln.split(":", 1)[1].strip())
                elif ln.startswith("{{char}}:"):
                    cur = "c"
                    char_lines.append(ln.split(":", 1)[1].strip())
                elif cur == "c":
                    char_lines.append(ln)
                elif cur == "u":
                    user_lines.append(ln)
            if user_lines and char_lines:
                prompt = " ".join(user_lines).strip()
                answer = "\n".join(char_lines).strip()
                k = h(answer)
                if k not in seen:
                    seen.add(k)
                    out.append({"prompt": prompt, "answer": answer, "tag": "persona_card",
                                "arm": "e2c", "source": "persona.chenshen.json"})
                    n_card += 1
    print("persona card dialogue pairs:", n_card, flush=True)

    random.Random(1337).shuffle(out)
    path = QD / "qwen_e2c_chenshen_s16.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = {"rows": len(out), "unique_answers": len({h(r["answer"]) for r in out}),
          "by_tag": dict(collections.Counter(r["tag"] for r in out)),
          "老周_rows": sum(1 for r in out if "老周" in r["answer"]),
          "陈深_rows": sum(1 for r in out if "陈深" in r["answer"]),
          "夜神月_rows": sum(1 for r in out if "夜神月" in r["answer"]),
          "老姚_rows": sum(1 for r in out if "老姚" in r["answer"]),
          "answer_chars": sum(len(r["answer"]) for r in out)}
    (QD / "qwen_e2c_chenshen_s16.summary.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path, st, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
