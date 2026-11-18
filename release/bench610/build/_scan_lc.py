import json,sys
from pathlib import Path
P=Path(r"C:\my_projects\Training-a-transformer-from-scratch\release\bench610")
sys.path.insert(0,str(P/"build")); import sft_scan,gen_longctx
its=gen_longctx.build()
h=sft_scan.scan([{"id":x["id"],"q":x["q"],"check":x["check"],"dim":"longctx"} for x in its],{x["id"]:x["gold"] for x in its},verbose=False)
print("hit",len(h))
for k,v in list(h.items())[:10]: print(k,{f:g[:3] for f,g in v.get("v3",{}).items()})
