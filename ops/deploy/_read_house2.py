import pathlib, re
t=pathlib.Path(".cache/play/陈深的家.html").read_text(encoding="utf-8",errors="ignore")
# 房间名
print("== 房间 ==")
for m in re.finditer(r"(\w+):\s*\{\s*name:'([^']+)'", t):
    print(m.group(1), "->", m.group(2))
# 每房间物品名
print("== 房间物品 ==")
i=t.find("const ROOMS")
seg=t[i:i+40000]
cur=None
for line in seg.splitlines():
    m=re.match(r"\s{2}(\w+):\s*\{\s*name:'([^']+)'", line)
    if m: cur=m.group(2); print("\n##", cur)
    m2=re.search(r"name:'([^']+)'", line)
    if m2 and "desc:" in line: print("  -", m2.group(1))
# 彩蛋
print("== 彩蛋定义 ==")
for m in re.finditer(r"egg[s]?\s*[:=].{0,200}?name:'([^']+)'", t):
    print("-", m.group(1))
print("== state.eggs 相关 ==")
for m in re.finditer(r"eggs\[([^\]]+)\]", t):
    pass
print("count egg mentions:", t.count("egg"))
