# -*- coding: utf-8 -*-
"""Text-model contract field extraction from (perfect) OCR text: the OCR+LLM route baseline."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys

sys.path.insert(0, "<HOME>/repo")
spec = importlib.util.spec_from_file_location("ev610", "<HOME>/repo/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
from tokenizers import Tokenizer  # noqa: E402

TOK = Tokenizer.from_file(ev.TOK)
PROMPT = ('问：下面是资料原文，请像抄录员一样把关键信息摘出来，每行一条：\n'
          '甲方：…\n乙方：…\n金额：…\n日期：…\n编号：…\n条款：…\n'
          '只输出这些行，不要调用工具，不要解释。\n文字：{text}\n答：')
def parse_lines(ans):
    out = {"parties": [], "amount": [], "dates": [], "contract_no": [], "clauses": []}
    for line in ans.splitlines():
        line = line.strip()
        m = re.match(r"(甲方|乙方|金额|日期|编号|条款)[:：]\s*(.+)", line)
        if not m:
            continue
        k, v = m.group(1), m.group(2).strip()
        if k in ("甲方", "乙方"):
            out["parties"].append(v)
        elif k == "金额":
            out["amount"].append(v)
        elif k == "日期":
            out["dates"].append(v)
        elif k == "编号":
            out["contract_no"].append(v)
        else:
            out["clauses"].append(v)
    return out


def norm(s):
    return re.sub(r"[\s\u3000,，.。:：;；()（）【】\[\]“”\"'、/\\\-_]", "", str(s).lower())


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def score(gold, pred):
    fields = {}
    for f in ("parties", "amount", "dates", "contract_no", "clauses"):
        g = [x for x in (gold.get(f) or []) if str(x).strip()]
        if not g:
            continue
        p = pred.get(f) if isinstance(pred, dict) else None
        pt = norm(" | ".join(p) if isinstance(p, list) else str(p or ""))
        hits = sum(1 for x in g if norm(x) and norm(x) in pt)
        fields[f] = {"n": len(g), "hits": hits, "ok": hits == len(g)}
    if not fields:
        return None
    return {"fields": fields, "page_score": sum(1 for v in fields.values() if v["ok"]) / len(fields)}


def main():
    ckpt, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = [json.loads(l) for l in open(pathlib.Path(data) / "gold.jsonl", encoding="utf-8")]
    m = ev.build(ckpt)
    results = []
    agg = {}
    for i, r in enumerate(rows, 1):
        text = r["page_text"][:1800]
        ans = ev.gen(m, TOK, PROMPT.format(text=text), max_new=200, ban=4)
        pred = parse_json(ans) or parse_lines(ans)
        sc = score(r["gold"], pred) if pred else None
        if sc:
            for f, v in sc["fields"].items():
                d = agg.setdefault(f, [0, 0])
                d[0] += int(v["ok"])
                d[1] += 1
        results.append({"image": r["image"], "pred": pred, "raw": ans[:300], "score": sc})
        if i % 10 == 0:
            print(i, "/", len(rows), flush=True)
    parse_rate = round(100 * sum(1 for x in results if x["pred"]) / len(results), 1)
    summ = {"n": len(results), "parse_rate": parse_rate,
            "fields": {f: {"ok": v[0], "pages": v[1], "acc": round(100 * v[0] / v[1], 1)} for f, v in agg.items()}}
    pages = [x["score"]["page_score"] for x in results if x["score"]]
    summ["page_field_score"] = round(100 * sum(pages) / max(1, len(pages)), 1)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps({"ckpt": ckpt, "summary": summ, "rows": results},
                                            ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
