# -*- coding: utf-8 -*-
"""开放题（open20-v2）答案质量复核：事实/切题/帮助性。

用法：
  python ops/eval/_judge_open.py --answers .cache/open20_v2_factfix.jsonl \
      --questions docs/bench/open20_v2.jsonl --out .cache/open_open_judge.json
对每条答案，结合题面与 expect 要点，调用 DeepSeek 输出 JSON：
{"fact_ok": true/false, "helpful": 1-5, "note": "..."}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = (ROOT / ".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
SYS = ("你是严格的质量评审。根据问题、参考要点和模型答案，判断："
       "(1) 答案是否存在明显事实错误/编造（fact_ok）；"
       "(2) 是否切题、有帮助、不过度啰嗦（helpful 1-5 分）；"
       "只输出 JSON 对象 {\"fact_ok\": true/false, \"helpful\": 1-5, \"note\": \"一句中文理由\"}。")


def judge(q: str, expect: str, ans: str) -> dict:
    user = f"问题：{q}\n参考要点：{expect}\n模型答案：{ans[:1200]}"
    body = {"model": "deepseek-chat", "temperature": 0,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    for attempt in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            obj = json.loads(m.group(0)) if m else {}
            if "fact_ok" in obj:
                return {"fact_ok": bool(obj["fact_ok"]), "helpful": int(obj.get("helpful", 0)),
                        "note": str(obj.get("note", ""))[:200]}
        except Exception:
            time.sleep(1 + attempt)
    return {"fact_ok": None, "helpful": 0, "note": "judge_fail"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True)
    ap.add_argument("--questions", default=str(ROOT / "docs/bench/open20_v2.jsonl"))
    ap.add_argument("--out", default=str(ROOT / ".cache/open_open_judge.json"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    qs = {int(r["id"]): r for r in (json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip())}
    byq = {r["q"]: r for r in qs.values()}
    report = {}
    for spec in a.answers:
        path, name = spec.rsplit(":", 1)
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pairs = []
        for r in rows:
            q = r.get("q", "")
            it = byq.get(q)
            if not it:
                continue
            pairs.append((q, it.get("expect", ""), r.get("a", ""), it.get("id")))
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(lambda p: judge(p[0], p[1], p[2]), pairs))
        items = []
        for (q, exp, ans, qid), v in zip(pairs, res):
            items.append({"id": qid, "q": q, "ans": ans, "expect": exp, **v})
        ok = sum(1 for x in items if x["fact_ok"] is True)
        help_avg = round(sum(x["helpful"] for x in items) / max(len(items), 1), 2)
        report[name] = {"n": len(items), "fact_ok": ok, "helpful_avg": help_avg, "items": items}
        print(f"{name}: n={len(items)} fact_ok={ok}/{len(items)} helpful_avg={help_avg}")
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
