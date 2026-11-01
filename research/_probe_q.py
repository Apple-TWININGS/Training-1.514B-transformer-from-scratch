import json
items=[it for it in json.load(open("docs/bench/bench300-v3.json",encoding="utf-8")) if 251<=int(it["id"])<=300]
for it in items:
    q=it.get("q") or ""
    if any(k in q for k in ("为什么","原因","理由")):
        print(it["id"], it["dim"], q)
