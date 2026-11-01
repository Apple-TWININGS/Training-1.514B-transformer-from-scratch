"""检查 webchat.py 里温度开关的四处改动是否都在（只读）。"""
import pathlib

s = pathlib.Path(r"ops\chat\webchat.py").read_text(encoding="utf-8")
checks = [
    ('<select id="temp"', "UI-A 温度下拉"),
    ('<select id="tempB"', "UI-B 温度下拉"),
    ('<input id="tempC"', "bench 温度输入"),
    ("temp=temp, seed=1", "生成调用用 temp"),
    ("temp = max(0.0, min(1.5", "后端解析温度"),
    ("temp=temp, budget=budget", "meta 里带 temp"),
    ('temp:parseFloat', "前端 A 传 temp"),
    ("temp:parseFloat(($('tempB')", "前端 B 传 temp"),
    ("temp: ($('tempC')", "bench 传 temp"),
]
for pat, what in checks:
    n = s.count(pat)
    print(f"{'OK ' if n else 'MISS'} x{n}  {what}")
print("temp=0.0 残留:", s.count("temp=0.0, seed=1"))
