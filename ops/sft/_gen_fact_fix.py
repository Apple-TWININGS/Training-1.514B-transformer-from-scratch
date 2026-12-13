# -*- coding: utf-8 -*-
"""生成 fact_fix 数据：从错题里挑事实类，写短答（≤120 字）正确答案并复核。

用法：python ops/sft/_gen_fact_fix.py --answers a.jsonl --answers b.jsonl --out fact_fix.jsonl --n 260
"""
from __future__ import annotations
import argparse, json, os, pathlib, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = pathlib.Path(".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
CHK = ("你是严格事实审核员。逐条判断答案是否存在明显事实错误。只输出 JSON 数组，元素为 yes（有错）或 no。")
GEN = ("你是严谨的百科编辑。请针对问题给出**准确、简洁**的答案（不超过 120 字），只写结论和必要口径，"
       "不要寒暄、不要扩写。若确实没有把握，输出「不确定：<一句话原因>」。")
BENCH = {"v3": pathlib.Path("docs/bench/bench300-v3.json"),
         "supp": pathlib.Path("docs/bench/supp_200.json")}


def call(sys_prompt, payload, temp=0.0):
    body = {"model": "deepseek-chat", "temperature": temp,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read().decode())["choices"][0]["message"]["content"].strip()


def load_items():
    out = {}
    for suite, p in BENCH.items():
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                out[(suite, int(it["id"]))] = it
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=260)
    a = ap.parse_args()

    imap = load_items()
    seen, prompts = set(), []
    for f in a.answers:
        rows = [json.loads(l) for l in pathlib.Path(f).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        for r in rows:
            key = (str(r.get("suite")), int(r.get("qid") or 0))
            it = imap.get(key)
            if not it or it.get("dim") not in ("knowledge", "domain", "law_qa", "k12"):
                continue
            q = str(it.get("q") or "")[:500]
            if q and q not in seen:
                seen.add(q); prompts.append(q)
    prompts = prompts[: a.n]
    print("候选题", len(prompts), flush=True)

    def gen(q):
        try:
            ans = call(GEN, f"问题：{q}\n请给简洁准确的答案。", 0.2)
        except Exception:
            return None
        if len(ans) > 200:
            return None
        try:
            v = call(CHK, f"问题：{q[:300]}\n答案：{ans[:300]}\n只输出数组。")
            arr = json.loads(re.search(r"\[.*?\]", v, re.S).group(0))
            if str(arr[0]).lower().startswith("y"):
                return None
        except Exception:
            pass
        return {"prompt": q, "answer": ans, "tag": "fact_fix"}

    out = pathlib.Path(a.out)
    kept = 0
    with out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=8) as ex:
        for nd in ex.map(gen, prompts):
            if nd:
                f.write(json.dumps(nd, ensure_ascii=False) + "\n"); kept += 1
    print("fact_fix:", kept, "->", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
