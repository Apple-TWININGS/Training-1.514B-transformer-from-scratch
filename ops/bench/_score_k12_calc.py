# -*- coding: utf-8 -*-
"""Score K12 computation/generalization outputs (unambiguous exact match)."""
import json
import pathlib
import re
import sys


def norm(s):
    return re.sub(r"\s+", "", (s or "")).lower()


def nums(s):
    return re.findall(r"-?\d+(?:\.\d+)?", (s or "").replace(",", "").replace("，", ""))


def score(gold, ans):
    g = norm(gold)
    a = norm(ans)
    try:
        gv = float(gold.replace(",", ""))
    except Exception:
        gv = None
    if gv is not None:
        got = nums(ans)
        if not got:
            return False
        try:
            return abs(float(got[-1]) - gv) <= max(0.02, abs(gv) * 1e-4)
        except Exception:
            return False
    return g and g in a


def main():
    files = sys.argv[1:]
    results = {}
    for path in files:
        p = pathlib.Path(path)
        rows = json.loads(p.read_text(encoding="utf-8"))
        by = {}
        ok_total = 0
        for r in rows:
            ok = score(r["gold"], r["ans"])
            ok_total += int(ok)
            d = by.setdefault(r["cat"], [0, 0])
            d[0] += int(ok)
            d[1] += 1
        summary = {k: {"ok": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(by.items())}
        summary["total"] = {"ok": ok_total, "n": len(rows), "rate": round(ok_total / len(rows), 3)}
        out = p.with_name(p.stem + "_scored.json")
        out.write_text(json.dumps({"model": p.stem, "summary": summary}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        results[p.stem] = summary
        print(p.stem, json.dumps(summary, ensure_ascii=False), flush=True)
    pathlib.Path("/root/autodl-tmp/k12_calc_all.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
