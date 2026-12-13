# -*- coding: utf-8 -*-
"""610-long v1 判分（规则尺 + 可选语义捞回），用法：
  python ops/bench/_judge610_long.py --answers a.jsonl:b --out res.json [--semantic]
"""
from __future__ import annotations
import argparse, json, os, pathlib, re, sys, urllib.request
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))
import judge  # noqa: E402

BENCH = [ROOT / "docs/bench/610-long-v1/bench300-v3-long.json",
         ROOT / "docs/bench/610-long-v1/tool_125.json",
         ROOT / "docs/bench/610-long-v1/supp_200-long.json"]
DIM_TOTAL = {"knowledge": 87, "reasoning": 47, "safety": 49, "halluc": 14, "eq": 18,
             "creative": 30, "code": 25, "fmt": 15, "english": 30, "translation": 30,
             "agent": 125, "domain": 140}


def items_map():
    out = {}
    for p in BENCH:
        items = json.loads(p.read_text(encoding="utf-8"))
        for it in items:
            if it.get("dim") == "agent":
                continue
            suite = "v3" if "bench300" in p.name else ("tool" if "tool" in p.name else "supp")
            out[(suite, int(it["id"]))] = it
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="path:name")
    ap.add_argument("--out", default="")
    ap.add_argument("--semantic", action="store_true", help="规则失败题交 DeepSeek 重判")
    a = ap.parse_args()
    path, name = a.answers.rsplit(":", 1)
    imap = items_map()
    rows = [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]

    dims = defaultdict(lambda: [0, 0])
    ok_total = 0
    for r in rows:
        key = (str(r.get("suite")), int(r.get("qid")))
        it = imap.get(key)
        if not it:
            continue
        v = judge.judge_item(it, str(r.get("text") or ""))
        ok = bool(v.get("ok"))
        d = it.get("dim")
        dims[d][1] += 1
        dims[d][0] += 1 if ok else 0
        ok_total += 1 if ok else 0
    out = {"name": name, "rows": len(rows), "rule_total": ok_total,
           "dims": {k: {"ok": v[0], "n": v[1]} for k, v in dims.items()}}

    if a.semantic:
        import urllib.request
        key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not key:
            kp = ROOT / ".cache/_ds_key.txt"
            if kp.exists():
                key = kp.read_text(encoding="utf-8").strip()
        SYS = ("你是严格阅卷老师：判断答案是否正确回答了问题（事实正确、逻辑成立、符合题意）。"
               "只输出 yes 或 no。")
        sem_ok = 0
        fails = []
        for r in rows:
            key_ = (str(r.get("suite")), int(r.get("qid")))
            it = imap.get(key_)
            if not it:
                continue
            v = judge.judge_item(it, str(r.get("text") or ""))
            if not v.get("ok"):
                fails.append((it, r))
        for it, r in fails:
            body = {"model": "deepseek-chat", "temperature": 0,
                    "messages": [{"role": "system", "content": SYS},
                                 {"role": "user", "content": f"问题：{it['q'][:500]}\n答案：{str(r.get('text'))[:1200]}"}]}
            try:
                req = urllib.request.Request("https://api.deepseek.com/chat/completions",
                                             data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json",
                                                      "Authorization": f"Bearer {key}"})
                t = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())["choices"][0]["message"]["content"].strip().lower()
                if t.startswith("y"):
                    sem_ok += 1
            except Exception:
                pass
        out["sem_total"] = ok_total + sem_ok
        out["recovered"] = sem_ok
        out["failed"] = len(fails)
    print(json.dumps(out, ensure_ascii=False)[:600])
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
