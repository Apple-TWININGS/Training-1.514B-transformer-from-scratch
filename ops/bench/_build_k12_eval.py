# -*- coding: utf-8 -*-
"""Build a 200-item K12 knowledge + common-sense exam (180 textbook-grounded + 20 trick)."""
from __future__ import annotations
import os

import concurrent.futures as cf
import json
import pathlib
import random
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
SRC = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\k12_src")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\eval_k12_200.jsonl")
TRICK = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\trick_20.json")
RND = random.Random(20261208)
SYS = "你是中学命题老师。所有题目和答案必须严格依据给定教材原文，不引用原文之外的知识。"


def call(user, temp=0.6, mt=4000, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            import time
            time.sleep(4 * (i + 1))
    return ""


def parse_list(text):
    text = re.sub(r"^```(json)?", "", (text or "").strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


def gen_from_file(path: pathlib.Path, n=10):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    start = min(1500, max(0, len(raw) // 10))
    chunk = raw[start:start + 9000]
    user = (f"下面是一段教材原文：\n{chunk}\n\n请出 {n} 道题：6 道单选（每题 4 个选项 A/B/C/D，答案写字母）、"
            "2 道填空、2 道简答。答案必须能在原文中找到。只输出 JSON 数组："
            '[{"type":"mcq","q":"...","options":["A. ...","B. ...","C. ...","D. ..."],"a":"A"},'
            '{"type":"fill","q":"...","a":"..."},{"type":"short","q":"...","a":"..."}]')
    items = parse_list(call(user))
    out = []
    for it in items:
        q = str(it.get("q", "")).strip()
        a = str(it.get("a", "")).strip()
        if not q or not a:
            continue
        typ = it.get("type") if it.get("type") in ("mcq", "fill", "short") else "short"
        if typ == "mcq":
            opts = [str(o).strip() for o in (it.get("options") or [])][:4]
            if len(opts) < 4:
                continue
            m = re.match(r"^([A-D])", a)
            if not m:
                continue
            out.append({"type": "mcq", "q": q, "options": opts, "a": m.group(1)})
        else:
            out.append({"type": typ, "q": q, "a": a})
    return out


def valid(item, chunk):
    a = item.get("a", "")
    core = re.sub(r"\s+", "", a)
    if item["type"] == "mcq":
        return True
    return len(core) >= 3


def main():
    files = sorted(SRC.glob("*.txt"))
    dim_of = lambda p: p.name.split("__")[1] if "__" in p.name else "综合"
    rows = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(gen_from_file, p): p for p in files}
        for f in cf.as_completed(futs):
            p = futs[f]
            try:
                got = f.result()
            except Exception as e:
                print("fail", p.name[:30], e, flush=True)
                got = []
            for it in got:
                it["dim"] = dim_of(p)
                it["src"] = p.name.split("__")[0] + "__" + dim_of(p)
                rows.append(it)
            print(p.name[:36], "items", len(got), "total", len(rows), flush=True)
    seen, uniq = set(), []
    for r in rows:
        k = re.sub(r"\s+", "", r["q"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print("unique", len(uniq), flush=True)
    # take up to 180
    RND.shuffle(uniq)
    picked = uniq[:180]
    # append trick 20
    trick = json.loads(TRICK.read_text(encoding="utf-8"))
    trick = trick if isinstance(trick, list) else trick.get("items", [])
    trick_rows = []
    for t in trick:
        trick_rows.append({"type": "trick", "dim": "常识", "q": t["q"], "a": t.get("want", ""),
                           "check": t.get("check")})
    out = picked + trick_rows
    with open(OUT, "w", encoding="utf-8") as f:
        for i, r in enumerate(out, 1):
            r["id"] = i
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(out), "->", OUT, flush=True)
    from collections import Counter
    print(Counter(r["dim"] for r in out), Counter(r["type"] for r in out), flush=True)


if __name__ == "__main__":
    main()
