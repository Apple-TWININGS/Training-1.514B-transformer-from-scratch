import pathlib, re, json
p=pathlib.Path(".cache/play/陈深的故事第二部.html")
t=p.read_text(encoding="utf-8",errors="ignore")
def grab(name):
    i=t.find(name+" =")
    if i<0: return None
    j=t.find("{",i) if t.find("{",i)>0 else t.find("[",i)
    # 粗略截取到匹配括号
    depth=0; start=j
    for k in range(j,len(t)):
        if t[k] in "{[": depth+=1
        elif t[k] in "}]":
            depth-=1
            if depth==0: return t[start:k+1]
    return None
for name in ["CHAR_NAMES","CHAR_SUBS","CHAPTERS","ENDINGS"]:
    s=grab(name)
    if s:
        s=s[:1500]
        print("="*20,name); print(s)
