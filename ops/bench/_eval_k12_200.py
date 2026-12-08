# -*- coding: utf-8 -*-
"""Score a checkpoint on the 200-item K12/common-sense exam (on 051/002 GPU)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys

sys.path.insert(0, "/root/repo")
spec = importlib.util.spec_from_file_location("ev610", "/root/repo/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
from tokenizers import Tokenizer  # noqa: E402

TOK = Tokenizer.from_file(ev.TOK)


def norm(s):
    return re.sub(r"[\s，。！？、：；\"'（）()\[\]【】《》·,.!?:;\-]", "", (s or "").lower())


def bigrams(t):
    t = norm(t)
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else ({t} if t else set())


def score(item, ans):
    typ = item["type"]
    a = (ans or "").strip()
    if typ == "mcq":
        m = re.search(r"\b([A-D])\b", a)
        if not m:
            return False, "no_letter"
        return m.group(1) == item["a"], f"got={m.group(1)} want={item['a']}"
    if typ == "trick":
        checks = (item.get("check") or {}).get("all") or []
        if checks:
            for group in checks:
                if all(any(str(w) in a for w in g) for g in group):
                    return True, "ok"
            return False, "check_fail"
        return norm(item.get("a", ""))[:6] in norm(a), "substr"
    # fill / short: recall of gold key terms
    g = bigrams(item["a"])
    if not g:
        return False, "empty_gold"
    hit = sum(1 for bg in g if bg in norm(a))
    return hit / len(g) >= 0.5, f"recall={hit / len(g):.2f}"


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    items = [json.loads(l) for l in open("/root/autodl-tmp/eval_k12_200.jsonl", encoding="utf-8")]
    model = ev.build(ckpt)
    rows = []
    for it in items:
        q = it["q"]
        if it["type"] == "mcq":
            q = q + "（只回答选项字母 A/B/C/D）"
        ans = ev.gen(model, TOK, "问：" + q + "\n答：", max_new=120, ban=4)
        ok, why = score(it, ans)
        rows.append({"id": it["id"], "dim": it["dim"], "type": it["type"], "ok": bool(ok), "ans": ans[:200], "why": why})
    by = {}
    for r in rows:
        d = by.setdefault(r["dim"], [0, 0])
        d[0] += int(r["ok"])
        d[1] += 1
    summary = {k: {"ok": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(by.items())}
    total_ok = sum(1 for r in rows if r["ok"])
    summary["total"] = {"ok": total_ok, "n": len(rows), "rate": round(total_ok / len(rows), 3)}
    pathlib.Path(out).write_text(json.dumps({"ckpt": ckpt, "summary": summary, "rows": rows},
                                            ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
