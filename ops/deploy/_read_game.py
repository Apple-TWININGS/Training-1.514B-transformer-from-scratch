import pathlib, re, html
p=pathlib.Path(".cache/play/陈深的家.html")
t=p.read_text(encoding="utf-8",errors="ignore")
# 去掉脚本样式，取正文
body=t
body=re.sub(r"<script.*?</script>","",body,flags=re.S)
body=re.sub(r"<style.*?</style>","",body,flags=re.S)
text=re.sub(r"<[^>]+>","\n",body)
text=html.unescape(text)
lines=[l.strip() for l in text.splitlines() if l.strip()]
print("lines:", len(lines))
print("\n".join(lines[:120]))
print("=== 按钮/选项上下文 ===")
for m in re.finditer(r"<button[^>]*>(.*?)</button>", t, re.S):
    s=re.sub(r"<[^>]+>","",m.group(1)); s=html.unescape(s).strip()
    if s: print("-", s[:60])
