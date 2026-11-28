import pathlib, json, re
from docx import Document
base=pathlib.Path(".cache/play")
for fn in ["10个结局.docx","霸总考研实录.docx","陈远之：我是大模型转世.docx"]:
    p=base/fn
    d=Document(str(p))
    txt="\n".join(par.text for par in d.paragraphs if par.text.strip())
    print("="*30, fn, "chars:", len(txt))
    print(txt[:900].replace("\n"," / "))
for fn in ["陈深的家.html","陈深的故事第二部.html"]:
    t=(base/fn).read_text(encoding="utf-8",errors="ignore")
    title=re.search(r"<title>(.*?)</title>",t,re.S)
    print("="*30, fn, "chars:", len(t), "title:", title.group(1)[:60] if title else None)
    print("script/links:", len(re.findall(r"<script", t)), "| 可选按钮:", len(re.findall(r"<button", t)))
