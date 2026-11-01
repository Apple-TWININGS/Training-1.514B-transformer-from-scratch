# -*- coding: utf-8 -*-
"""扫这批新素材（卡片 / 面试 / 校园 / 城市 / 宇宙）：看它们是什么结构、能进哪一路训练。

判据很简单：
- 有「问/答」或「题目/答案」结构 → 能直接做 SFT；
- 有大量知识点短句（卡片）→ 需要**生成 QA** 才能用（或当预训练补充，量太小）；
- 有叙事/场景 → 当人设线设定参考，不进训练。
"""
import json
import pathlib
import re

BASE = pathlib.Path(r"C:\Users\wangx37\.dsh\attachments\v1\files")
FILES = {
    "风控量化卡片": "6c/6cd285ecf86bf8c408e191ef1a46afeb37c8af8408fa1382339ed0ac8f5ef43b/风控量化卡片.html",
    "工程师卡片": "64/64b25fd99fdb2f5ae60cc6d7412809bd063b35284fa8250eb314fae6ccd48345/工程师卡片.html",
    "工科卡片": "0e/0ef2c56a7f509e6a1a5ed87ea05cb7f866735e96a25b852aef407c231d62e394/工科卡片.html",
    "贵系大二": "d5/d54fb60c3e77bf3e7bd8b4214bc03ae27c13c73fd52f947bcd618e79622d0688/贵系大二.html",
    "贵系大一V2": "d1/d1ab2599163794db7ed895270c450878163b1bc9f18f2346e7e6799aa1710a7e/贵系大一V2.html",
    "理科卡片": "0d/0dbe7052fde6dfc6b9473829d445db684595392150fa532311232765a2289897/理科卡片.html",
    "清华校园": "04/04fc3b58c185259822c52e3178667c08f2994027c9afd65afec67a1ede632ae3/清华校园.html",
    "清华校园V2": "03/03945c78347e3eae9998a124179b4ea33c2a825f9baf693f869231a74472fffa/清华校园V2.html",
    "五道口": "20/20ed97ba8950a54d9ee2ac9ff6c8df31cae10f17525725da0369b0a980af9a39/五道口.html",
    "宇宙": "ff/ff01e917dc20f81adb1a6e3859c28adccde47e35d56c39840d241a8d0b0ed314/宇宙.html",
    "波士顿": "1c/1c078d7b2224779e390d7a2541756b25fee4f0ee55ad74c3cb103f55bf35ffb4/波士顿.html",
    "大厂面试": "1d/1db6a364e02c4838b0a18c1aa82e5d560e32996c0ac93571fa2c074517249d12/大厂面试.html",
    "大厂面试V1": "67/672586225aefcae7765b0a243e43e1b0214c6980f7c394c3900a8802facb4c4c/大厂面试V1.html",
    "大厂面试V2": "54/5444ee2e603a9feed89c509ecc1a068c1ab778b8c2be56b1d08526880967f440/大厂面试V2.html",
}


def text_of(p: pathlib.Path) -> str:
    raw = p.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S)
    raw = re.sub(r"<[^>]+>", "\n", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    return re.sub(r"\n{2,}", "\n", raw)


out = {}
for name, rel in FILES.items():
    p = BASE / rel
    if not p.is_file():
        print(f"{name}: 缺失")
        continue
    t = text_of(p)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    qa = len(re.findall(r"(问[:：]|题目[:：]|答案[:：]|解析[:：])", t))
    fences = t.count("```")
    lines = [x.strip() for x in t.splitlines() if len(x.strip()) > 8]
    out[name] = {"chars": len(t), "cjk": cjk, "qa_hits": qa, "code_fences": fences,
                 "lines": len(lines), "path": rel}
    print(f"\n== {name} ==")
    print(f"  字符 {len(t):,} · 汉字 {cjk:,} · QA 标记 {qa} · 代码块 {fences//2} · 有效行 {len(lines)}")
    for s in lines[:4]:
        print("   ", s[:96])

pathlib.Path("ops/_new_materials_scan.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
print("\n→ ops/_new_materials_scan.json")
