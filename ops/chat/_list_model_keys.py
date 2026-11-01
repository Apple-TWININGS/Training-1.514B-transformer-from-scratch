"""列出页面 MODELS 里所有 arm 键（只读）。"""
import re
import pathlib

s = pathlib.Path(r"ops\chat\webchat.py").read_text(encoding="utf-8")
i = s.find("MODELS = {")
# 取到第一个只在行首出现的 '}' 结束
body = s[i:]
keys = re.findall(r'^\s{4}"([^"]+)":', body, re.M)
print(f"{len(keys)} 个臂")
print(", ".join(keys))
