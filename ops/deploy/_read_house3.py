import pathlib, re
t=pathlib.Path(".cache/play/陈深的家.html").read_text(encoding="utf-8",errors="ignore")
i=t.find("const ROOMS")
seg=t[i:i+60000]
keys=["study","shanghai","zhongguancun","airoom","travel","london","boston","ballroom","bedroom","weihai","hotpot","garden","terrace","galaxy","livingroom","hall","archive","master"]
# 找每个房间块边界
starts=[]
for m in re.finditer(r"\n\s{2}(\w+):\s*\{\s*\n?\s*name:'([^']+)'", seg):
    starts.append((m.start(), m.group(1), m.group(2)))
for idx,(pos,key,name) in enumerate(starts):
    if key not in keys: continue
    end=starts[idx+1][0] if idx+1<len(starts) else len(seg)
    block=seg[pos:end]
    items=re.findall(r"id:'([^']+)',\s*name:'([^']+)'[^\n]*?desc:'([^']*)'", block, re.S)
    print("##", name, f"({key})")
    for iid, inm, desc in items[:14]:
        print(f"   - {inm}: {desc[:80]}")
