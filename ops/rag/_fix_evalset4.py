"""修 _evalset4.py：频次门槛降到 2，并修 gold=None 的打印崩溃。"""
from __future__ import annotations

import ast
import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\rag\_evalset4.py")
s = P.read_text(encoding="utf-8")
s = s.replace('freq[x["term"]] >= 3 and noun_like', 'freq[x["term"]] >= 2 and noun_like')
s = s.replace("""    for x in items[:10]:
        print(f"   [{x['freq']:3d}] {x['q']}")
        print(f"         {x['gold'][:74]}")""",
              """    for x in items[:10]:
        gold = (x["gold"] or "（不可答）")[:74]
        print(f"   [{x['freq']:3d}] {x['q']}")
        print(f"         {gold}")""")
s = s.replace('print(f"定义句 {len(cand)} · 频次≥3 {sum(1 for x in cand if freq[x[\'term\']]>=3)} · "',
              'print(f"定义句 {len(cand)} · 频次≥2 {sum(1 for x in cand if freq[x[\'term\']]>=2)} · "')
ast.parse(s)
P.write_text(s, encoding="utf-8")
print("✅ 已修")
