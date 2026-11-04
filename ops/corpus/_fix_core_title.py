"""修 _dedup_pdfs.py / _inspect_pdf_groups.py 的 core_title：
把「结尾 -N 是分卷号」这条规则正确实现（PowerShell 转义把上版改坏了）。
"""
from __future__ import annotations

import ast
import pathlib
import re

NEW = '''def core_title(name: str) -> str:
    """归一化书名。结尾的 -N / _N / (N) 视为**分卷号**，必须保留在键里。

    为什么：`2016-2023年清华大学912...答案-1.pdf ... -20.pdf` 是 20 个分卷，
    合起来才是一整套；并成一组后「留最全」会把其余 19 卷删掉。
    """
    vol = ""
    m = re.search(r"[-_ ](\\d{1,3})(?:\\.pdf)?$", name, re.I)
    if m:
        vol = "#" + m.group(1)
    s = name
    s = re.sub(r"\\.pdf$", "", s, flags=re.I)
    s = re.sub(r"_?\\d{12,}(_\\d+)?", "", s)
    s = re.sub(r"(?i)z-lib(rary)?(\\.org)?|libgen|epub", "", s)
    s = re.sub(r"(扫描版|清晰版|高清版|带笔记|带书签|完整版|修订版|原书|影印版|中文版|英文版|珍藏版)", "", s)
    s = re.sub(r"第\\s*[0-9一二三四五六七八九十]+\\s*版", "", s)
    s = re.sub(r"[\\[\\]【】()（）「」《》]", "", s)
    s = re.sub(r"[\\s_\\-—·．.,，:：]+", "", s)
    s = re.sub(r"\\d+$", "", s)
    return (s.strip().lower() + vol)
'''

for p in (pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\corpus\_dedup_pdfs.py"),
          pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\corpus\_inspect_pdf_groups.py")):
    src = p.read_text(encoding="utf-8", errors="replace")
    #: 用正则把旧的 core_title 整段替换掉（到下一个顶层 def 之前）
    pat = re.compile(r"def core_title\(name: str\) -> str:.*?\n(?=\ndef |\nclass |\Z)", re.S)
    if not pat.search(src):
        print(f"⚠️ {p.name} 没找到 core_title")
        continue
    src2 = pat.sub(lambda _m: NEW + "\n", src, count=1)
    ast.parse(src2)
    p.write_text(src2, encoding="utf-8")
    print(f"✅ {p.name} 已重写 core_title")
