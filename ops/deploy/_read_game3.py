import pathlib, re
p=pathlib.Path(".cache/play/陈深的故事第二部.html")
t=p.read_text(encoding="utf-8",errors="ignore")
print("== 章节 ==")
for m in re.finditer(r"\{[^{}]*id:'(ch[^']+)'[^{}]*\}", t):
    s=m.group(0).replace("\n"," ")
    if "title" in s: print(s[:180])
print("== 结局 ==")
for m in re.finditer(r"\{[^{}]*key:'([a-z_]+)'[^{}]*title:'([^']+)'[^{}]*\}", t):
    print(m.group(1), "|", m.group(2)[:40], "| node:", re.search(r"node:'([^']+)'", m.group(0)).group(1) if "node:" in m.group(0) else "")
