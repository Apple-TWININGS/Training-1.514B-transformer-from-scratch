# -*- coding: utf-8 -*-
"""用 1123 题库给 DeepSeek-Flash（deepseek-flash 端点）跑 610 答卷。"""
import concurrent.futures as cf, json, pathlib, sys, time, urllib.request
ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "sk-097bed55f7f941a2a419a9b694418c73"
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
def load():
    items = []
    for f, key in [("docs/bench/bench300-v3-1123.json","v3"), ("dist/20261122/bench/tool_125.json","tool"), ("dist/20261122/bench/supp_200.json","supp")]:
        d = json.loads((ROOT/f).read_text(encoding="utf-8"))
        its = d.get("items") if isinstance(d, dict) else d
        for it in its:
            items.append((key, it))
    return items
def call(item):
    suite, it = item
    max_tok = int(it.get("max_tok") or 256)
    payload = {"model": MODEL, "temperature": 0, "max_tokens": max(256, min(max_tok, 2048)),
               "messages": [{"role": "user", "content": f"问：{it['q']}\n答："}]}
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            txt = str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            return {"suite": suite, "qid": it.get("id", it.get("qid")), "text": txt}
        except Exception as ex:
            if attempt == 2: return {"suite": suite, "qid": it.get("id", it.get("qid")), "text": "", "err": str(ex)[:80]}
            time.sleep(2 * (attempt + 1))
def main():
    items = load()
    out = pathlib.Path(".cache/dsflash_610.jsonl")
    with cf.ThreadPoolExecutor(max_workers=8) as ex, open(out, "w", encoding="utf-8") as f:
        for i, r in enumerate(ex.map(call, items), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 50 == 0: print(i, "done", flush=True)
    print("saved", out)
if __name__ == "__main__":
    main()
