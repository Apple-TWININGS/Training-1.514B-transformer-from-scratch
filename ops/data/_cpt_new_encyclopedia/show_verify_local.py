# -*- coding: utf-8 -*-
import json
m = json.load(open("ops/data/_cpt_new_encyclopedia/remote_result/manifest.json", encoding="utf-8"))
print(type(m["profiles"]["zhwiki"]["verify"]), str(m["profiles"]["zhwiki"]["verify"])[:500])
v = json.load(open("ops/data/_cpt_new_encyclopedia/remote_result/verify_final.json", encoding="utf-8"))
print(v.keys())
print({k: (type(x).__name__, list(x.keys())[:8] if isinstance(x, dict) else str(x)[:100]) for k, x in v.items()})
