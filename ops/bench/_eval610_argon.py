# -*- coding: utf-8 -*-
"""Gemini-4-Argon（runapi）610 答卷。"""
import concurrent.futures as cf, json, pathlib, time, urllib.request
ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "runapi_1e9d64626c797dde9546629e9e0eb348cf2c0a02b4b2fe07399b0d8a77ce2339"
URL = "https://runapi.ai/v1/chat/completions"
MODEL = "gemini-4-argon"
SYS = "你是中文助手。请完整作答：先给结论，再给必要的理由或步骤。"
def load():
    items = []
    for f, key, skip_agent in [("docs/bench/bench300-v3-1123.json","v3",True),
                               ("dist/20261122/bench/tool_125.json","tool",False),
                               ("dist/20261122/bench/supp_200.json","supp",False)]:
        d = json.loads((ROOT/f).read_text(encoding="utf-8"))
        its = d.get("items") if isinstance(d, dict) else d
        for it in its:
            if skip_agent and it.get("dim") == "agent": continue
            items.append((key, it))
    return items
def call(item):
    suite, it = item
    payload = {"model": MODEL, "temperature": 0, "max_tokens": 2048,
               "messages": [{"role":"system","content":SYS},{"role":"user","content":f"问：{it['q']}\n答："}]}
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY,"User-Agent":"Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read().decode("utf-8","replace"))
            txt = str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            return {"suite":suite,"qid":it.get("id",it.get("qid")),"text":txt}
        except Exception as ex:
            if attempt==2: return {"suite":suite,"qid":it.get("id",it.get("qid")),"text":"","err":str(ex)[:80]}
            time.sleep(2*(attempt+1))
def main():
    items = load(); out = pathlib.Path(".cache/argon_610.jsonl")
    print("items", len(items), flush=True)
    with cf.ThreadPoolExecutor(max_workers=6) as ex, open(out,"w",encoding="utf-8") as f:
        for i,r in enumerate(ex.map(call,items),1):
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
            if i%50==0: print(i,"done",flush=True)
    print("saved", out)
if __name__=="__main__": main()
