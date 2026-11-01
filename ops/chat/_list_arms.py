"""列出页面能用的 arm 键，并确认 _resolve_model 读的是哪个字段（只读）。"""
import pathlib
import re

s = pathlib.Path(r"ops\chat\webchat.py").read_text(encoding="utf-8")

i = s.find("def _resolve_model")
print("=== _resolve_model ===")
print(s[i:i + 1200])

j = s.find("MODELS = {")
seg = s[j:j + 3000]
keys = re.findall(r'^\s+"([^"]+)":', seg, re.M)
print("\n=== MODELS 键（前 40 个）===")
print(", ".join(keys[:40]))
print("\n=== 与 500M 相关的键 ===")
print([k for k in re.findall(r'"([^"]+)":', s[:s.find("def _load")]) if "500" in k][:20])
