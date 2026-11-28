import pathlib, re, json
base=pathlib.Path(".cache/play")
for fn in ["陈深的家.html","陈深的故事第二部.html"]:
    t=(base/fn).read_text(encoding="utf-8",errors="ignore")
    print("="*30, fn, len(t))
    for kw in ["彩蛋","egg","rooms","ITEMS","items","结局","choices","scenes"]:
        n=t.count(kw)
        if n: print(f"  {kw}: {n}")
    # 找可能的 JSON 数据块
    for m in re.finditer(r"(?:const|let|var)\s+([A-Za-z_]{2,20})\s*=\s*[\[{]", t):
        print("  var:", m.group(1))
