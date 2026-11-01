"""最后一搏：当年那批短题，用三种模板（问/答 · 续写 · 裸）各跑一遍，看哪种能撞上。

线索：历史答案以「言里有了。」「陈深的想法。」这种**半句**开头，说明当时的提示词可能
不是干净的 `问：…\\n答：`，而更接近「续写」或「裸」。这里用 m250 那批短题（原始答案短、
不依赖上下文）在现存最老臂 `r4c` 上做三模板对照。

用法：python ops/eval/_tmpl_probe.py [--url http://127.0.0.1:8766/chat/stream]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request

SRC = pathlib.Path("docs/evidence-20261030/shen_qa.json")
ARMS = ["r4c", "r13b", "M500L_S12"]
TPL = ["qa", "cont", "raw"]


def clean(p: str) -> str:
    s = p.strip()
    if s.startswith("问："):
        s = s[2:]
    for tag in ("   [模板：问/答]", "   [模板：续写]", " [模板：问/答]", " [模板：续写]"):
        s = s.replace(tag, "")
    return s.strip()


def call(url: str, arm: str, prompt: str, tpl: str) -> str:
    body = json.dumps({"model": arm, "prompt": prompt, "n": 64, "no_repeat": 3,
                       "rep_penalty": 1.0, "tpl": tpl, "temp": 0.0,
                       "top_p": 0.9, "top_k": 40, "history": [], "no_persona": True}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=600) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            o = json.loads(raw)
            if o.get("t") == "d":
                text += o.get("v") or ""
            elif o.get("t") == "end":
                text = o.get("text") or text
    return text


def norm(t: str) -> str:
    return "".join((t or "").split()).strip("。！？,，. ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8766/chat/stream")
    args = ap.parse_args()

    recs = [r for r in json.loads(SRC.read_text(encoding="utf-8")) if r["arm"] == "m250"]
    # 只挑短的、且题面自洽的
    recs = [r for r in recs if (r["tokens"] or 0) <= 30][:8]
    hits = {(a, t): 0 for a in ARMS for t in TPL}
    for r in recs:
        q = clean(r["prompt"])
        line = [f"{q[:16]!r:<20}", f"原: {r['answer'][:22]!r:<26}"]
        for arm in ARMS:
            for tpl in TPL:
                got = call(args.url, arm, q, tpl)
                ok = norm(got) == norm(r["answer"])
                if ok:
                    hits[(arm, tpl)] += 1
                line.append(f"{arm}/{tpl}:{'O' if ok else '.'}")
        print(" ".join(line), flush=True)

    print("\n== 命中统计（共 %d 题）==" % len(recs))
    for a in ARMS:
        print(f"  {a:<12}" + "  ".join(f"{t}={hits[(a, t)]}" for t in TPL))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
