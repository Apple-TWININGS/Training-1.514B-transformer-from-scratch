# -*- coding: utf-8 -*-
"""K12 200 exam for HF causal LMs (external small models)."""
from __future__ import annotations

import json
import pathlib
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def norm(s):
    return re.sub(r"[\s，。！？、：；\"'（）()\[\]【】《》·,.!?:;\-]", "", (s or "").lower())


def bigrams(t):
    t = norm(t)
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else ({t} if t else set())


def score(item, ans):
    typ = item["type"]
    a = (ans or "").strip()
    if typ == "mcq":
        letters = re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", a)
        if not letters:
            return False, "no_letter"
        return letters[-1] == item["a"], f"got={letters[-1]} want={item['a']}"
    if typ == "trick":
        checks = (item.get("check") or {}).get("all") or []
        if checks:
            for group in checks:
                if all(any(str(w) in a for w in g) for g in group):
                    return True, "ok"
            return False, "check_fail"
        return norm(item.get("a", ""))[:6] in norm(a), "substr"
    g = bigrams(item["a"])
    if not g:
        return False, "empty_gold"
    hit = sum(1 for bg in g if bg in norm(a))
    return hit / len(g) >= 0.5, f"recall={hit / len(g):.2f}"


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    items = [json.loads(l) for l in open("/root/autodl-tmp/eval_k12_200.jsonl", encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                                 device_map="cuda", trust_remote_code=True)
    model.eval()
    has_template = bool(getattr(tok, "chat_template", None))
    rows = []
    for it in items:
        q = it["q"]
        if it["type"] == "mcq":
            q += "（只回答选项字母 A/B/C/D）"
        if has_template:
            msgs = [{"role": "user", "content": q}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = "问：" + q + "\n答："
        ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=220, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        ans = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, why = score(it, ans)
        rows.append({"id": it["id"], "dim": it["dim"], "type": it["type"], "ok": bool(ok),
                     "ans": ans[:300], "why": why})
    by = {}
    for r in rows:
        d = by.setdefault(r["dim"], [0, 0])
        d[0] += int(r["ok"])
        d[1] += 1
    summary = {k: {"ok": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(by.items())}
    total_ok = sum(1 for r in rows if r["ok"])
    summary["total"] = {"ok": total_ok, "n": len(rows), "rate": round(total_ok / len(rows), 3)}
    pathlib.Path(out).write_text(json.dumps({"model": model_dir, "summary": summary, "rows": rows},
                                            ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
