import pathlib, re, json
t=pathlib.Path(".cache/play/陈深的家.html").read_text(encoding="utf-8",errors="ignore")
# 提取 ROOMS 对象键名与中文名
i=t.find("const ROOMS")
seg=t[i:i+4000] if i>=0 else ""
print("ROOMS seg:", seg[:1500].replace("\n"," "))
print("="*20)
# 结局 ENDS
j=t.find("ENDS")
print("ENDS seg:", t[j:j+3000].replace("\n"," ")[:2500])
