# -*- coding: utf-8 -*-
"""重抽：这批页面是 JS 单页应用，内容都在**字符串字面量**里。

上一版用"按 JS 词法切段"丢了公式和英文（把 "LR vs 随机森林" 切成 "和 随机森林 的区别"），
技术卡片这样就废了。正确做法是**只取字符串字面量**（`"..."` / `'...'` / 反引号），
反转义后保留原样 —— 公式、英文缩写、代码都不会丢。

产出覆盖 `docs/素材-卡片与叙事/<名字>.md`。
"""
import json
import pathlib
import re

BASE = pathlib.Path(r"C:\Users\wangx37\.dsh\attachments\v1\files")
OUT = pathlib.Path("docs/素材-卡片与叙事")
FILES = {
    "风控量化卡片": "6c/6cd285ecf86bf8c408e191ef1a46afeb37c8af8408fa1382339ed0ac8f5ef43b/风控量化卡片.html",
    "工程师卡片": "64/64b25fd99fdb2f5ae60cc6d7412809bd063b35284fa8250eb314fae6ccd48345/工程师卡片.html",
    "工科卡片": "0e/0ef2c56a7f509e6a1a5ed87ea05cb7f866735e96a25b852aef407c231d62e394/工科卡片.html",
    "理科卡片": "0d/0dbe7052fde6dfc6b9473829d445db684595392150fa532311232765a2289897/理科卡片.html",
    "贵系大一V2": "d1/d1ab2599163794db7ed895270c450878163b1bc9f18f2346e7e6799aa1710a7e/贵系大一V2.html",
    "贵系大二": "d5/d54fb60c3e77bf3e7bd8b4214bc03ae27c13c73fd52f947bcd618e79622d0688/贵系大二.html",
    "清华校园": "04/04fc3b58c185259822c52e3178667c08f2994027c9afd65afec67a1ede632ae3/清华校园.html",
    "清华校园V2": "03/03945c78347e3eae9998a124179b4ea33c2a825f9baf693f869231a74472fffa/清华校园V2.html",
    "五道口": "20/20ed97ba8950a54d9ee2ac9ff6c8df31cae10f17525725da0369b0a980af9a39/五道口.html",
    "宇宙": "ff/ff01e917dc20f81adb1a6e3859c28adccde47e35d56c39840d241a8d0b0ed314/宇宙.html",
    "波士顿": "1c/1c078d7b2224779e390d7a2541756b25fee4f0ee55ad74c3cb103f55bf35ffb4/波士顿.html",
    "大厂面试": "1d/1db6a364e02c4838b0a18c1aa82e5d560e32996c0ac93571fa2c074517249d12/大厂面试.html",
    "大厂面试V1": "67/672586225aefcae7765b0a243e43e1b0214c6980f7c394c3900a8802facb4c4c/大厂面试V1.html",
    "大厂面试V2": "54/5444ee2e603a9feed89c509ecc1a068c1ab778b8c2be56b1d08526880967f440/大厂面试V2.html",
}
CJK = re.compile(r"[\u4e00-\u9fff]")
#: 只匹配字符串字面量；`(?!\\)` 避免吃到转义引号
LITERAL = re.compile(r'"((?:[^"\\]|\\.){4,800})"|\'((?:[^\'\\]|\\.){4,800})\'')


def unescape(s: str) -> str:
    s = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), s)
    for a, b in (("\\n", "\n"), ("\\t", " "), ('\\"', '"'), ("\\'", "'"), ("\\\\", "\\")):
        s = s.replace(a, b)
    return s


OUT.mkdir(parents=True, exist_ok=True)
stats = {}
for name, rel in FILES.items():
    p = BASE / rel
    if not p.is_file():
        print(f"{name}: 缺失")
        continue
    raw = p.read_text(encoding="utf-8", errors="ignore")
    seen, parts = set(), []
    for m in LITERAL.finditer(raw):
        s = unescape(m.group(1) or m.group(2)).strip()
        if len(s) < 6 or not CJK.search(s):
            continue
        if re.fullmatch(r"[\s\W_]+", s):
            continue
        if s in seen:
            continue
        seen.add(s)
        parts.append(s)
    text = "\n".join(parts)
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    stats[name] = {"chars": len(text), "lines": len(parts)}
    print(f"{name:12s} {len(text):>7,} 字符 · {len(parts):>5,} 条")
    for s in parts[:3]:
        print("    " + s[:100])

pathlib.Path("ops/_new_materials_scan.json").write_text(
    json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n合计 {sum(v['chars'] for v in stats.values()):,} 字符 → {OUT}")
