import json,sys
from pathlib import Path
P=Path(r"C:\my_projects\Training-a-transformer-from-scratch\release\bench610")
sys.path.insert(0,str(P/"build")); import gen_longctx
ITS=gen_longctx.build()
items=[json.loads(l) for l in (P/"items/610.jsonl").read_text(encoding="utf-8").splitlines()]
gold=[json.loads(l) for l in (P/"items/gold.jsonl").read_text(encoding="utf-8").splitlines()]
have={x["id"] for x in items}
for x in ITS:
    if x["id"] not in have:
        items.append({k:x[k] for k in ("id","dim","cls","q","want","check","max_tok")})
        gold.append({"qid":x["id"],"dim":x["dim"],"gold":x["gold"],"src":"new_longctx"})
items.sort(key=lambda x:x["id"]); gold.sort(key=lambda x:int(x["qid"]))
with (P/"items/610.jsonl").open("w",encoding="utf-8",newline="\n") as f:
    for x in items: f.write(json.dumps(x,ensure_ascii=False)+"\n")
with (P/"items/gold.jsonl").open("w",encoding="utf-8",newline="\n") as f:
    for x in gold: f.write(json.dumps(x,ensure_ascii=False)+"\n")
print("total",len(items))
